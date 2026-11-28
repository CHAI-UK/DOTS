import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import dots_causal
from dots_causal import DOTS, make_lagged, perform_eval
from dots_causal.eval_utils import get_result_adjmat
from dots_causal.pruning import R_SCRIPTS_DIR, cam_pruning
from dots_causal.utils import apply_temporal_constraint, full_DAG, get_soft_transitive_closure_from_orderings

needs_r = pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_public_api():
    assert dots_causal.__version__
    assert callable(dots_causal.DOTS)


def test_r_scripts_are_packaged():
    for name in ["cam_pruning.R", "pruning.R", "selGam.R", "train_gam.R"]:
        assert (R_SCRIPTS_DIR / name).is_file()


def test_full_dag_and_temporal_constraint():
    A = full_DAG([0, 1, 2, 3])
    assert A.sum() == 6
    out = apply_temporal_constraint(np.ones((4, 4)), nb_timesteps=2, nb_variables=2)
    assert out.shape == (4, 4)


@needs_r
def test_cam_pruning_runs_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # R sources must not depend on the cwd
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=300)
    x1 = np.sin(x0) + 0.1 * rng.normal(size=300)
    x2 = rng.normal(size=300)
    X = np.stack([x0, x1, x2], axis=1)
    adj = cam_pruning(full_DAG([0, 1, 2]), X, 0.001)
    assert adj.shape == (3, 3)
    assert adj[0, 1] == 1


@needs_r
def test_pruning_cutoff_controls_kept_edges(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=300)
    x1 = np.sin(x0) + 0.1 * rng.normal(size=300)
    x2 = rng.normal(size=300)  # independent of x0 and x1
    X = np.stack([x0, x1, x2], axis=1)
    candidates = full_DAG([0, 1, 2])
    strict = cam_pruning(candidates, X, 0.001)
    keep_all = cam_pruning(candidates, X, 1.0)
    assert strict[0, 1] == 1 and strict[0, 2] == 0    # spurious parent of x2 removed
    assert np.array_equal(keep_all, candidates)       # p < 1 for every candidate parent


def test_pruning_cutoff_is_passed_to_pruning():
    assert DOTS().cutoff == 0.001                     # default unchanged
    assert DOTS(pruning_cutoff=0.05).cutoff == 0.05


# ---------------------------------------------------------------- lagging

@pytest.mark.skipif(not (DATA_DIR / "samples.csv").exists(), reason="repository data not available")
def test_make_lagged_reproduces_demo_lagged_data():
    # The lagged file used for the paper's demo must be reproduced exactly.
    samples = pd.read_csv(DATA_DIR / "samples.csv")
    expected = pd.read_csv(DATA_DIR / "samples_lagged.csv")
    lagged = make_lagged(samples, max_lag=1)
    assert list(lagged.columns) == list(expected.columns)
    assert np.array_equal(lagged.to_numpy(), expected.to_numpy())


def test_make_lagged_layout_and_default_names():
    X = np.arange(10, dtype=float).reshape(5, 2)  # rows: t=0..4, columns: 2 variables
    lagged = make_lagged(X, max_lag=2)
    assert list(lagged.columns) == ["X1_lag0", "X2_lag0", "X1_lag1", "X2_lag1", "X1_lag2", "X2_lag2"]
    assert lagged.shape == (3, 6)
    # first row: lag0 = t=2, lag1 = t=1, lag2 = t=0
    assert lagged.iloc[0].tolist() == [4, 5, 2, 3, 0, 1]


@pytest.mark.parametrize("data, match", [
    (np.array([1.0, 2.0, 3.0]), "2D"),
    (np.array([[1.0, np.nan], [2.0, 3.0]]), "NaN"),
    (np.ones((1, 2)), "more than max_lag"),
    (pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"]), "unique"),
    (pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "numeric"),
])
def test_make_lagged_rejects_bad_input(data, match):
    with pytest.raises(ValueError, match=match):
        make_lagged(data, max_lag=1)


# ---------------------------------------------------------------- parameters

@pytest.mark.parametrize("kwargs, match", [
    (dict(max_lag=-1), "max_lag"),
    (dict(max_lag=1.5), "max_lag"),
    (dict(max_lag=0), "allow_instantaneous"),
    (dict(voting_threshold=1.0), "voting_threshold"),
    (dict(n_orderings=0), "n_orderings"),
    (dict(n_orderings=200), "n_orderings"),
    (dict(pruning_cutoff=0.0), "pruning_cutoff"),
    (dict(pruning_cutoff=1.5), "pruning_cutoff"),
])
def test_dots_rejects_bad_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DOTS(**kwargs)


def test_dots_arguments_are_keyword_only():
    # 0.1.0 code like DOTS(n_nodes) must fail loudly rather than be read as max_lag.
    with pytest.raises(TypeError):
        DOTS(6)
    DOTS(max_lag=0, allow_instantaneous=True)  # valid


def test_voting_threshold():
    orderings = [[0, 1, 2], [0, 1, 2], [2, 1, 0]]
    any_vote = get_soft_transitive_closure_from_orderings(orderings)
    majority = get_soft_transitive_closure_from_orderings(orderings, threshold=0.5)
    assert any_vote[0, 2] and any_vote[2, 0]       # each direction appears in some ordering
    assert majority[0, 2] and not majority[2, 0]   # only 0 -> 2 is in a majority
    assert np.array_equal(any_vote, get_soft_transitive_closure_from_orderings(orderings, 0.0))


def test_perform_eval_infers_names_with_underscores():
    names = ["temp_a_lag0", "temp_b_lag0", "temp_a_lag1", "temp_b_lag1"]
    adj = pd.DataFrame(0, index=names, columns=names)
    adj.loc["temp_a_lag1", "temp_b_lag0"] = 1
    truth = get_result_adjmat(adj, ["temp_a", "temp_b"])
    result = perform_eval(truth, adj)  # variable names inferred from the _lag0 columns
    assert result["s_f1"].iloc[0] == 1.0 and result["w_f1"].iloc[0] == 1.0


# ---------------------------------------------------------------- fitting

def _toy_series(n=400):
    """Two variables where `cause` at t-1 drives `effect_var` at t."""
    rng = np.random.default_rng(0)
    cause = rng.normal(size=n)
    effect = np.zeros(n)
    effect[1:] = np.tanh(2 * cause[:-1])
    effect += 0.1 * rng.normal(size=n)
    return pd.DataFrame({"cause": cause, "effect_var": effect})


def _small_dots(epochs, **kwargs):
    return DOTS(max_lag=1, epochs=epochs, batch_size=128, nn_depth_mul=1, steps=10, n_orderings=2, **kwargs)


@needs_r
def test_fit_returns_named_graph(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = _toy_series()
    with pytest.warns(UserWarning, match="final epoch"):
        graph = _small_dots(epochs=5).fit(data)
    names = ["cause_lag0", "effect_var_lag0", "cause_lag1", "effect_var_lag1"]
    assert isinstance(graph, pd.DataFrame)
    assert list(graph.index) == names and list(graph.columns) == names
    assert set(np.unique(graph.to_numpy())) <= {0, 1}
    assert graph.loc[["cause_lag0", "effect_var_lag0"], ["cause_lag1", "effect_var_lag1"]].to_numpy().sum() == 0  # no future -> past
    assert graph.loc[["cause_lag0", "effect_var_lag0"], ["cause_lag0", "effect_var_lag0"]].to_numpy().sum() == 0  # no instantaneous


@needs_r
@pytest.mark.filterwarnings("ignore:Training ran for")
def test_fit_accepts_arrays_and_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = _toy_series().to_numpy()
    graph = _small_dots(epochs=5, normalize=False, voting_threshold=0.5, allow_instantaneous=True).fit(data)
    assert list(graph.columns) == ["X1_lag0", "X2_lag0", "X1_lag1", "X2_lag1"]


@needs_r
def test_dots_fit_with_model_selection(tmp_path, monkeypatch):
    # > 310 epochs: validation-based best-model selection runs (first check at epoch 310)
    monkeypatch.chdir(tmp_path)
    graph = _small_dots(epochs=320).fit(_toy_series())
    assert graph.shape == (4, 4)


@needs_r
def test_dots_refit_same_instance(tmp_path, monkeypatch):
    # best_loss used to carry over between fits, so a second fit could crash.
    monkeypatch.chdir(tmp_path)
    model = _small_dots(epochs=320, random_state=0)
    data = _toy_series()
    model.fit(data)
    model.best_loss = -float("inf")  # worst case: nothing in the second fit could beat it
    assert model.fit(data).shape == (4, 4)


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}


def _same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _initial_state(seed):
    model = _small_dots(5, random_state=seed)
    model._seed()
    model._build(4)
    return _state(model)


def test_random_state_reproducible_weight_init():
    assert _same_state(_initial_state(0), _initial_state(0))
    assert not _same_state(_initial_state(0), _initial_state(1))


@needs_r
@pytest.mark.filterwarnings("ignore:Training ran for")
def test_random_state_reproducible_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = _toy_series()
    runs = []
    for seed in [0, 0, 1]:
        model = _small_dots(epochs=20, random_state=seed)
        graph = model.fit(data)
        runs.append((graph, _state(model)))
    (g_a, w_a), (g_b, w_b), (_, w_c) = runs
    assert g_a.equals(g_b)
    assert _same_state(w_a, w_b)       # same seed: identical trained weights
    assert not _same_state(w_a, w_c)   # different seed: different training run
