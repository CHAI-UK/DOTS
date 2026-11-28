"""Tests for the Python port of mgcv-based CAM pruning.

Reference values were computed with R 4.3 / mgcv 1.9-1. The tests marked
``needs_r`` compare directly against the original R implementation
(tests/r_reference/) and are skipped when R with mgcv is not installed.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dots_causal.gam import (GAMFit, _prob_weighted_chisq_positive, gam_pvalues, r_sample,
                             tprs_basis)
from dots_causal.pruning import cam_pruning
from dots_causal.utils import full_DAG

R_REFERENCE = Path(__file__).resolve().parent / "r_reference"


def _has_mgcv():
    if shutil.which("Rscript") is None:
        return False
    return subprocess.run(["Rscript", "-e", "library(mgcv)"], capture_output=True).returncode == 0


needs_r = pytest.mark.skipif(not _has_mgcv(), reason="R with mgcv not installed")


def test_r_sample_reproduces_r():
    # R: set.seed(1); sample(1:4999, 2000)[1:5] - 1
    assert r_sample(4999, 2000, seed=1)[:5].tolist() == [1016, 4774, 2176, 1532, 4566]
    # R: set.seed(1); sample(1:70000, 2000)[1:5] - 1
    assert r_sample(70000, 2000, seed=1)[:5].tolist() == [24387, 59520, 43306, 69585, 11570]


@pytest.mark.parametrize("lam, dof, expected", [
    ([1, 1, 1.3, 0.7, -25 / 4990], [1, 1, 1, 1, 4990], 9.79132641588e-05),
    ([1, 1.6, 0.4, -3 / 990], [1, 1, 1, 990], 0.372500434498),
])
def test_weighted_chisq_matches_davies(lam, dof, expected):
    # mgcv's psum.chisq (Davies' algorithm, tol = 2e-5) vs Imhof's formula
    assert _prob_weighted_chisq_positive(lam, dof) == pytest.approx(expected, abs=1e-6)


def _reference_data(n, q):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, q))
    y = np.sin(X[:, 0]) + 0.05 * X[:, 1] + 0.3 * rng.normal(size=n)
    return y, X


@pytest.mark.parametrize("n, q, expected", [
    (300, 2, [0.0, 0.0248792502536377]),
    # > 2000 points: mgcv subsamples 2000 knots with R's RNG
    (4999, 3, [0.0, 0.0, 0.268841325480376]),
])
def test_gam_pvalues_match_mgcv(n, q, expected):
    # R: summary(gam(y ~ s(x1, k=10) + ..., data))$s.pv
    pv = gam_pvalues(*_reference_data(n, q))
    for got, want in zip(pv, expected):
        if want == 0.0:
            assert got < 1e-12
        else:
            assert got == pytest.approx(want, rel=1e-4)


def test_gam_edf_match_mgcv():
    y, X = _reference_data(300, 2)
    fit = GAMFit(y, [tprs_basis(X[:, j], 10) for j in range(2)])
    edf = [fit.edf[sl].sum() for sl in fit.term_slices]
    assert edf == pytest.approx([6.046792, 7.027922], abs=1e-4)  # R: m$edf summed per smooth


def test_binary_covariate_is_fitted_unpenalised():
    # mgcv errors when a covariate has fewer unique values than k; the port fits it linearly
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2, size=300).astype(float)
    x = rng.normal(size=300)
    y = 2 * b + np.sin(x) + 0.1 * rng.normal(size=300)
    pv = gam_pvalues(y, np.column_stack([b, x]))
    assert pv[0] < 1e-6 and pv[1] < 1e-6


# ------------------------------------------------------------------ direct comparison with R

def _r_cam_pruning(A, X, cutoff, tmp_path):
    np.savetxt(tmp_path / "data.csv", X, delimiter=",", fmt="%.17g")
    np.savetxt(tmp_path / "dag.csv", A, delimiter=",", fmt="%d")
    script = (R_REFERENCE / "cam_pruning.R").read_text()
    for key, value in {"{R_DIR}": R_REFERENCE.as_posix(),
                       "{PATH_DATA}": (tmp_path / "data.csv").as_posix(),
                       "{PATH_DAG}": (tmp_path / "dag.csv").as_posix(),
                       "{PATH_RESULTS}": (tmp_path / "results.csv").as_posix(),
                       "{CUTOFF}": str(cutoff), "{VERBOSE}": "FALSE"}.items():
        script = script.replace(key, value)
    (tmp_path / "run.R").write_text(script)
    subprocess.run(["Rscript", "--vanilla", str(tmp_path / "run.R")], check=True, capture_output=True)
    return pd.read_csv(tmp_path / "results.csv").to_numpy()


def _nonlinear_dag_data(n, seed):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = np.tanh(2 * x0) + 0.3 * rng.normal(size=n)
    x2 = 0.5 * x0 ** 2 + 0.3 * rng.normal(size=n)
    x3 = np.sin(2 * x1) + 0.2 * x2 + 0.3 * rng.normal(size=n)
    x4 = rng.normal(size=n)
    return np.column_stack([x0, x1, x2, x3, x4])


@needs_r
@pytest.mark.parametrize("n, seed", [(500, 0), (2500, 1)])
def test_pruning_matches_r(n, seed, tmp_path):
    X = _nonlinear_dag_data(n, seed)
    X = (X - X.mean(0)) / X.std(0)
    candidates = full_DAG([0, 1, 2, 3, 4])
    expected = _r_cam_pruning(candidates, X, 0.001, tmp_path)
    assert np.array_equal(cam_pruning(candidates, X, 0.001), expected)
