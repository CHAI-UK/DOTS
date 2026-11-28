import shutil

import numpy as np
import pytest
import torch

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


def _toy_data(n=400):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    X[:, 0] += np.tanh(X[:, 2])
    return X


def _small_dots(epochs, random_state=None):
    return dots_causal.DOTS(4, epochs=epochs, batch_size=128, nn_depth_mul=1, steps=10,
                            random_state=random_state)


@needs_r
def test_dots_fit_with_model_selection(tmp_path, monkeypatch):
    # > 310 epochs: validation-based best-model selection runs (first check at epoch 310)
    monkeypatch.chdir(tmp_path)
    adj = _small_dots(epochs=320).fit(_toy_data(), nb_timesteps=2, nb_variables=2, nb_orderings=2)
    assert adj.shape == (4, 4)


@needs_r
def test_dots_fit_short_training_does_not_crash(tmp_path, monkeypatch):
    # Used to raise UnboundLocalError when epochs <= 310 (no validation checkpoint was taken).
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="final epoch"):
        adj = _small_dots(epochs=5).fit(_toy_data(), nb_timesteps=2, nb_variables=2, nb_orderings=2)
    assert adj.shape == (4, 4)


@needs_r
def test_dots_refit_same_instance(tmp_path, monkeypatch):
    # best_loss used to carry over between fits, so a second fit could crash.
    monkeypatch.chdir(tmp_path)
    model = _small_dots(epochs=320, random_state=0)
    X = _toy_data()
    model.fit(X, nb_timesteps=2, nb_variables=2, nb_orderings=2)
    model.best_loss = -float("inf")  # worst case: nothing in the second fit can beat it
    adj = model.fit(X, nb_timesteps=2, nb_variables=2, nb_orderings=2)
    assert adj.shape == (4, 4)


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}


def _same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_random_state_reproducible_weight_init():
    assert _same_state(_state(_small_dots(5, random_state=0)), _state(_small_dots(5, random_state=0)))
    assert not _same_state(_state(_small_dots(5, random_state=0)), _state(_small_dots(5, random_state=1)))


@needs_r
@pytest.mark.filterwarnings("ignore:Training ran for")
def test_random_state_reproducible_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X = _toy_data()
    runs = []
    for seed in [0, 0, 1]:
        model = _small_dots(epochs=20, random_state=seed)
        adj = model.fit(X, nb_timesteps=2, nb_variables=2, nb_orderings=2)
        runs.append((adj, _state(model)))
    (adj_a, w_a), (adj_b, w_b), (_, w_c) = runs
    assert np.array_equal(adj_a, adj_b)
    assert _same_state(w_a, w_b)       # same seed: identical trained weights
    assert not _same_state(w_a, w_c)   # different seed: different training run
