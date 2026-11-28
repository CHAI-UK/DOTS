import shutil

import numpy as np
import pytest

import dots_causal
from dots_causal.pruning import R_SCRIPTS_DIR, cam_pruning
from dots_causal.utils import apply_temporal_constraint, full_DAG

needs_r = pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")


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
def test_dots_fit_small(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 4))
    X[:, 0] += np.tanh(X[:, 2])
    # epochs must exceed 300: best-model checkpointing in train_score starts after epoch 300
    model = dots_causal.DOTS(4, epochs=320, batch_size=128, nn_depth_mul=1, steps=10)
    adj = model.fit(X, nb_timesteps=2, nb_variables=2, nb_orderings=2)
    assert adj.shape == (4, 4)
