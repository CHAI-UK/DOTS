import random
import warnings

import torch
import numpy as np
import pandas as pd

from ._compat import vmap, jacrev, jacfwd
from collections import Counter
from copy import deepcopy
from tqdm import tqdm
from itertools import permutations
from sklearn.mixture import GaussianMixture

from .gaussian_diffusion import GaussianDiffusion, UniformSampler, get_named_beta_schedule, \
        LossType, ModelMeanType, ModelVarType
from .nn import DiffMLP
from .pruning import cam_pruning
from .utils import full_DAG, get_soft_transitive_closure_from_orderings, apply_temporal_constraint, make_lagged

class DiffBase():
    """Low-level diffusion-based ordering and pruning on an already prepared data matrix.

    Most users want :class:`DOTS`, which works on raw time series. The network is
    created in :meth:`fit`, once the number of columns is known.
    """
    def __init__(self, masking = True, residue= True,
                epochs: int = int(3e3), batch_size : int = 1024, learning_rate : float = 0.001, nn_depth_mul=3, steps=1e2, esw=300,
                normalize=True, random_state=None, pruning_cutoff=0.001):
        self.random_state = random_state
        self.normalize = normalize
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        ## Diffusion parameters
        self.n_steps = int(steps)

        ## Diffusion training
        self.epochs = epochs
        self.batch_size = int(batch_size)
        self._init_batch_size = self.batch_size  # train_score shrinks batch_size to the data size
        self.learning_rate = learning_rate
        self.nn_depth_mul = nn_depth_mul
        self.early_stopping_wait = esw

        ## Topological Ordering
        self.n_votes = 3
        self.masking = masking
        self.residue = residue
        self.sorting = (not masking) and (not residue)
        ## Pruning
        self.cutoff = pruning_cutoff  # p-value threshold: a candidate parent is kept if p < cutoff

    def _build(self, n_nodes):
        """Create the diffusion schedule, network and optimiser for data with `n_nodes` columns."""
        self.n_nodes = n_nodes
        assert self.n_nodes > 1, "Not enough nodes, make sure the dataset contain at least 2 variables (columns)."
        betas = get_named_beta_schedule(schedule_name = "linear",
                                        num_diffusion_timesteps = self.n_steps, scale = 1,
                                        beta_start = 0.0001, beta_end = 0.02)
        self.gaussian_diffusion = GaussianDiffusion(betas = betas,
                                                    loss_type = LossType.MSE,
                                                    model_mean_type= ModelMeanType.EPSILON,#START_X,EPSILON
                                                    model_var_type= ModelVarType.FIXED_LARGE,
                                                    rescale_timesteps = True,
                                                    )
        self.schedule_sampler = UniformSampler(self.gaussian_diffusion)

        self.batch_size = self._init_batch_size
        self.model = DiffMLP(n_nodes, depth_mul= self.nn_depth_mul).to(self.device)
        n_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'MLP number of parameters {n_trainable_params}')
        self.model.float()
        self.opt = torch.optim.Adam(self.model.parameters(), float(self.learning_rate))
        self.val_diffusion_loss = []
        self.best_loss = float("inf")

    def _seed(self):
        """Seed the global RNGs that DOTS draws from (PyTorch, NumPy, `random`) if `random_state` is set.

        The Gaussian mixture step and the R pruning step already use fixed seeds.
        """
        if self.random_state is None:
            return
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)  # also seeds all CUDA devices

    def fit(self, X, constraint=False, inst_const=True, nb_timesteps=-1, nb_variables=-1, nb_orderings=10):
        """Fit on a prepared (e.g. already lagged) array; returns the adjacency matrix as an array."""
        self._seed()
        self._build(X.shape[1])
        X = self.normalize_data(X)
        self.train_score(X)
        order = self.topological_ordering(X)
        adj = self.pruning(order, X.detach().cpu().numpy())
        if constraint:
            adj = apply_temporal_constraint(adj, nb_timesteps, nb_variables, inst_const)
        return adj
    
    def normalize_data(self, X):
        if self.normalize:
            X = (X - X.mean(0, keepdims = True)) / X.std(0, keepdims = True)
        X = torch.FloatTensor(X).to(self.device)
        return X

    def pruning(self, order, X):
        return cam_pruning(full_DAG(order), X, self.cutoff)
    
    def pruning_adj(self, adj, X):
        return cam_pruning(adj, X, self.cutoff)
    
    def train_score(self, X, fixed = None):
        if fixed is not None:
            self.epochs = fixed
        # Validation-based checkpointing starts after this epoch (first check at epoch 310).
        best_model_state_epoch = 300
        best_model_state = None
        self.best_loss = float("inf")  # reset so a second fit() starts its own model selection
        self.model.train()
        n_samples = X.shape[0]
        self.batch_size = min(n_samples, self.batch_size)
        val_ratio = 0.2
        val_size = int(n_samples * val_ratio)
        train_size = n_samples - val_size 
        X = X.to(self.device)
        X_train, X_val = X[:train_size],X[train_size:]
        data_loader_val = torch.utils.data.DataLoader(X_val, min(val_size, self.batch_size))
        data_loader = torch.utils.data.DataLoader(X_train, min(train_size, self.batch_size), drop_last= True)
        pbar = tqdm(range(self.epochs), desc = "Training Epoch")
        for epoch in pbar:
            loss_per_step = []
            for steps, x_start in enumerate(data_loader):
                # apply noising and masking
                x_start = x_start.float().to(self.device)
                t, weights = self.schedule_sampler.sample(x_start.shape[0], self.device)
                noise = torch.randn_like(x_start).to(self.device)
                x_t = self.gaussian_diffusion.q_sample(x_start, t, noise=noise)
                # get loss function
                model_output = self.model(x_t, self.gaussian_diffusion._scale_timesteps(t))
                diffusion_losses = (noise - model_output) ** 2
                diffusion_loss = (diffusion_losses.mean(dim=list(range(1, len(diffusion_losses.shape)))) * weights).mean()
                loss_per_step.append(diffusion_loss.item())
                self.opt.zero_grad()
                diffusion_loss.backward()
                self.opt.step()
            if fixed is None:
                if epoch % 10 == 0 and epoch > best_model_state_epoch:
                    with torch.no_grad():
                        loss_per_step_val = []
                        for steps, x_start in enumerate(data_loader_val):
                            t, weights = self.schedule_sampler.sample(x_start.shape[0], self.device)
                            noise = torch.randn_like(x_start).to(self.device)
                            x_t = self.gaussian_diffusion.q_sample(x_start, t, noise=noise)
                            model_output = self.model(x_t, self.gaussian_diffusion._scale_timesteps(t))
                            diffusion_losses = (noise - model_output) ** 2
                            diffusion_loss = (diffusion_losses.mean(dim=list(range(1, len(diffusion_losses.shape)))) * weights).mean()
                            loss_per_step_val.append(diffusion_loss.item())
                        epoch_val_loss = np.mean(loss_per_step_val)

                        if self.best_loss > epoch_val_loss:
                            self.best_loss = epoch_val_loss
                            best_model_state = deepcopy(self.model.state_dict())
                            best_model_state_epoch = epoch
                    pbar.set_postfix({'Epoch Loss': epoch_val_loss})
                
                if epoch - best_model_state_epoch > self.early_stopping_wait: # Early stopping
                    break
        if fixed is None:
            if best_model_state is None:
                warnings.warn(
                    f"Training ran for {self.epochs} epochs, but validation-based model selection "
                    "only starts at epoch 310, so the weights from the final epoch are used. "
                    "Use epochs > 310 for early stopping and best-model selection."
                )
            else:
                print(f"Early stoping at epoch {epoch}")
                print(f"Best model at epoch {best_model_state_epoch} with loss {self.best_loss}")
                self.model.load_state_dict(best_model_state)

    def compute_hessian_get_leaves(self, X, steps_list, eval_batch_size, order, active_nodes):
        leaves_per_step = list()
        for step in steps_list:
            model_fn_functorch = self.get_model_function_with_residue(step, active_nodes, order)
            data_loader = torch.utils.data.DataLoader(X, eval_batch_size, drop_last=True, shuffle=False)
            hessian_diag_var = self.compute_hessian_diagonal(data_loader, active_nodes, model_fn_functorch)
            leaves = self.get_leaves(hessian_diag_var)
            leaves_per_step.append(leaves)
        # get intersection of leaves in leaves_per_step which is a list of lists
        all_leaves = [item for sublist in leaves_per_step for item in sublist]
        leaves_count = Counter(all_leaves)
        sorted_leaves = sorted(leaves_count, key=leaves_count.get, reverse=True)
        unique_leaves = sorted_leaves[:2] if len(sorted_leaves) > 2 else sorted_leaves
        print(f'Unique leaves: {unique_leaves}')
        # get numbers that appear more than once
        # leaves_appearing_more_than_once = [item for item, count in Counter(all_leaves).items() if count > 1]
        inner_order = [active_nodes[n] for n in unique_leaves]
        return unique_leaves, inner_order
    
    def topological_ordering(self, X, step = None, eval_batch_size = None):
        
        if eval_batch_size is None:
            eval_batch_size = self.batch_size
        eval_batch_size = min(eval_batch_size, X.shape[0])

        X = X[:self.batch_size]
        
        self.model.eval()
        order = []
        active_nodes = list(range(self.n_nodes))
        
        steps_list = [step] if step is not None else range(0, self.n_steps+1, self.n_steps//self.n_votes)
        if self.sorting:
            steps_list = [self.n_steps//2]
        pbar = tqdm(range(self.n_nodes-1), desc = "Nodes ordered ")
        leaf = None
        for jac_step in pbar:        
            leaves = []
            for i, steps in enumerate(steps_list):
                data_loader = torch.utils.data.DataLoader(X, eval_batch_size, drop_last = True)
                model_fn_functorch = self.get_model_function_with_residue(steps, active_nodes, order)
                hessian_diag_var = self.compute_hessian_diagonal(data_loader, active_nodes, model_fn_functorch)
                leaf_ = self.get_leaf(hessian_diag_var)
                if self.sorting:
                    order = leaf_.tolist()
                    order.reverse()
                    return order
                leaves.append(leaf_)

            leaf = Counter(leaves).most_common(1)[0][0]
            leaf_global = active_nodes[leaf]
            order.append(leaf_global)
            active_nodes.pop(leaf)


        order.append(active_nodes[0])
        order.reverse()

        return order

    def get_model_function_with_residue(self, step, active_nodes, order):
        t_functorch = (torch.ones(1)*step).long().to(self.device) # test if other ts or random ts are better, self.n_steps
        get_score_active = lambda x: self.model(x, self.gaussian_diffusion._scale_timesteps(t_functorch))[:,active_nodes]
        get_score_previous_leaves = lambda x: self.model(x, self.gaussian_diffusion._scale_timesteps(t_functorch))[:,order]
        def model_fn_functorch(X):
            score_active = get_score_active(X).squeeze()
            if self.residue and len(order) > 0:
                score_previous_leaves = get_score_previous_leaves(X).squeeze()
                hessian_ = jacfwd(get_score_previous_leaves)(X).squeeze()
                if len(order) == 1:
                    hessian_, score_previous_leaves = hessian_.unsqueeze(0), score_previous_leaves.unsqueeze(0)
                score_active += torch.einsum("i,ij -> j", score_previous_leaves/ hessian_[:, order].diag(),hessian_[:, active_nodes])
            return score_active
        return model_fn_functorch

    def get_masked(self, x, active_nodes):
        dropout_mask = torch.zeros_like(x).to(self.device)
        dropout_mask[:, active_nodes] = 1
        return (x * dropout_mask).float()
    
    def compute_hessian_diagonal(self, data_loader, active_nodes, model_fn_functorch):
        hessian = []
        for x_batch in data_loader:
            x_batch_dropped = self.get_masked(x_batch, active_nodes) if self.masking else x_batch
            hessian_ = vmap(jacrev(model_fn_functorch),randomness='same')(x_batch_dropped.unsqueeze(1)).squeeze()
            hessian.append(hessian_[...,active_nodes].detach().cpu().numpy())
        hessian = np.concatenate(hessian, 0)
        hessian_var = hessian.var(0)
        hessian_var_diag = hessian_var.diagonal()
        return hessian_var_diag
    
    def get_leaf(self, hess_var):
        var_sorted_nodes = np.argsort(hess_var)
        if self.sorting:
            return var_sorted_nodes
        leaf_current = var_sorted_nodes[0]
        return leaf_current

    def get_leaves(self, hess_var):
        # Assuming 'data' is your numpy array of non-negative floats
        data = hess_var.reshape(-1, 1)  # Reshape data for sklearn (if necessary)
        # Range of components to try
        n_components_range = range(2, max(data.shape[0]//2,3))

        lowest_bic = np.inf
        best_gmm = None

        # Fit GMMs with different numbers of components and select the best one
        for n_components in n_components_range:
            gmm = GaussianMixture(n_components=n_components, random_state=0)
            gmm.fit(data)
            bic = gmm.bic(data)
            if bic < lowest_bic:
                lowest_bic = bic
                best_gmm = gmm

        # Extract the means of the components
        component_means = best_gmm.means_.flatten()

        # Identify the component with the lowest mean
        min_mean_component = np.argmin(component_means)

        # Predict component assignments for each data point
        component_assignments = best_gmm.predict(data)

        # Select data points assigned to the component with the lowest mean
        selected_indices = np.where(component_assignments == min_mean_component)[0]
        # select the 2 smallest data components with selected_indices
        selected_indices = np.argsort(data[selected_indices].flatten())[:2]
        return selected_indices

class DOTS(DiffBase):
    """Diffusion Ordered Temporal Structure: causal discovery from time series.

    Example
    -------
    >>> data = pd.read_csv("data/samples.csv")        # one column per variable, rows in time order
    >>> graph = DOTS(max_lag=1, random_state=0).fit(data)

    All arguments are keyword-only.

    Parameters
    ----------
    max_lag : int, default 1
        Number of past time steps considered as causes. The data is expanded internally
        into columns ``<name>_lag0`` (current step) ... ``<name>_lag<max_lag>``.
    n_orderings : int, default 10
        Controls how many topological orderings are combined by voting: one ordering is
        computed at each of the diffusion time steps ``0, steps // n_orderings, ..., steps``
        (11 orderings with the defaults). Must be between 1 and ``steps``.
    voting_threshold : float, default 0.0
        An edge is kept as a candidate (before pruning) if it is consistent with more than
        this fraction of the orderings. ``0.0`` keeps edges allowed by any ordering (the
        method as published); higher values give sparser candidate graphs. In ``[0, 1)``.
    normalize : bool, default True
        Standardise each (lagged) column to zero mean and unit variance before training.
    allow_instantaneous : bool, default False
        Allow edges between variables at the same time step (``lag0 -> lag0``).
        By default only edges from the past to the present are returned.
    pruning_cutoff : float, default 0.001
        Significance level of the pruning step: for each variable, a GAM is fitted on its
        candidate parents and a parent is kept if its p-value is below this value. Higher
        values keep more edges. In ``(0, 1]``.
    epochs, batch_size, learning_rate, nn_depth_mul, steps, esw
        Training settings for the diffusion model (``steps``: diffusion time steps,
        ``esw``: early-stopping patience in epochs).
    masking, residue : bool, default True
        Variants of the leaf-finding procedure used to build each ordering.
    random_state : int or None, default None
        Seed for reproducible results. When set, the PyTorch, NumPy and `random`
        global RNGs are seeded at the start of `fit`, so two fits with the same seed
        give the same graph on the same data and hardware. Results on GPU may still
        differ slightly between runs. `None` leaves the RNGs untouched.

    Attributes
    ----------
    adjacency_ : pandas.DataFrame
        The graph from the last call to `fit` (same as its return value).
    """
    def __init__(self, *, max_lag=1, n_orderings=10, voting_threshold=0.0, normalize=True,
                allow_instantaneous=False, pruning_cutoff=0.001,
                epochs: int = int(3e3), batch_size : int = 1024, learning_rate : float = 0.001, nn_depth_mul=3, steps=1e2, esw=300,
                masking=True, residue=True, random_state=None):
        if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 0:
            raise ValueError(f"max_lag must be a non-negative integer, got {max_lag!r}")
        if max_lag == 0 and not allow_instantaneous:
            raise ValueError("max_lag=0 leaves no possible edges unless allow_instantaneous=True")
        if not 0.0 <= voting_threshold < 1.0:
            raise ValueError(f"voting_threshold must be in [0, 1), got {voting_threshold!r}")
        if not 1 <= n_orderings <= int(steps):
            raise ValueError(f"n_orderings must be between 1 and steps ({int(steps)}), got {n_orderings!r}")
        if not 0.0 < pruning_cutoff <= 1.0:
            raise ValueError(f"pruning_cutoff must be in (0, 1], got {pruning_cutoff!r}")
        super().__init__(masking, residue, epochs, batch_size, learning_rate, nn_depth_mul, steps, esw,
                         normalize, random_state, pruning_cutoff)
        self.max_lag = int(max_lag)
        self.n_orderings = n_orderings
        self.voting_threshold = voting_threshold
        self.allow_instantaneous = allow_instantaneous

    def fit(self, X):
        """Learn the causal graph of a multivariate time series.

        Parameters
        ----------
        X : pandas.DataFrame or array-like of shape (n_timesteps, n_variables)
            The raw (not lagged) time series, rows in time order. Column names are used
            for the graph; arrays get names ``X1, X2, ...``.

        Returns
        -------
        pandas.DataFrame of shape (n_variables * (max_lag + 1),) * 2
            Adjacency matrix with 0/1 entries over the lagged variables
            (``<name>_lag0`` ... ``<name>_lag<max_lag>``): ``graph.loc[cause, effect] == 1``
            means an estimated edge from ``cause`` to ``effect``.
        """
        lagged = make_lagged(X, self.max_lag)
        if len(lagged) < 10:
            raise ValueError(f"Not enough time steps: {len(lagged)} rows remain after lagging with max_lag={self.max_lag}")
        values = lagged.to_numpy(dtype=float, copy=True)  # writable copy (pandas may return a read-only view)
        if self.normalize and np.any(values.std(axis=0) == 0):
            constant = list(lagged.columns[values.std(axis=0) == 0])
            raise ValueError(f"Cannot standardise constant columns: {constant}")
        nb_variables = lagged.shape[1] // (self.max_lag + 1)

        self._seed()
        self._build(lagged.shape[1])
        X = self.normalize_data(values)
        self.train_score(X)
        steps_list = list(range(0, self.n_steps+1, self.n_steps//self.n_orderings))
        orders = list()
        for step in steps_list:
            order = self.topological_ordering(X, step=step)
            orders.append(order)
        adj_matrix = get_soft_transitive_closure_from_orderings(orders, self.voting_threshold)
        adj = self.pruning_adj(adj_matrix.astype(int), X.detach().cpu().numpy())
        adj = apply_temporal_constraint(adj, self.max_lag + 1, nb_variables,
                                        instantanous_constraint=not self.allow_instantaneous)
        self.adjacency_ = pd.DataFrame(np.asarray(adj, dtype=int), index=lagged.columns, columns=lagged.columns)
        return self.adjacency_