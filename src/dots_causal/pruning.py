"""CAM pruning (Bühlmann, Peters & Ernest, 2014) in pure Python.

Port of the R implementation used by the paper (``pruning.R``, ``selGam.R`` and
``train_gam.R`` with ``mgcv``): for each variable, an additive model on its
candidate parents is fitted and a parent is kept if the p-value of its smooth
term is below ``cutoff``. See :mod:`dots_causal.gam` for the GAM details.
"""
import numpy as np

from .gam import GAMFit, n_basis_functions, tprs_basis


def cam_pruning(A, X, cutoff, verbose=False, n_basis=10):
    """Prune the candidate DAG ``A`` (``A[i, j] == 1``: i -> j) using data ``X`` (n x d).

    Returns the pruned adjacency matrix (d x d, 0/1).
    """
    A = np.asarray(A)
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    pruned = np.zeros((d, d), dtype=int)
    bases = {}  # (column, k) -> (basis, penalty): parents are shared between children
    for child in range(d):
        parents = np.flatnonzero(A[:, child] == 1)
        if len(parents) == 0:
            continue
        k = n_basis_functions(n, len(parents), n_basis)
        for j in parents:
            if (j, k) not in bases:
                bases[(j, k)] = tprs_basis(X[:, j], k)
        pvalues = GAMFit(X[:, child], [bases[(j, k)] for j in parents]).term_pvalues()
        keep = parents[pvalues < cutoff]
        pruned[keep, child] = 1
        if verbose:
            print(f"pruning variable {child}: candidate parents {list(parents)}, "
                  f"p-values {np.round(pvalues, 6).tolist()}, kept {list(keep)}")
    return pruned
