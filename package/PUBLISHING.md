# Publishing `dots-causal` to PyPI

This folder is a self-contained Python package built from a **copy** of `../src`.
The research code in the repository root (`src/`, `demo.py`, `environment.yml`) is untouched.

## What differs from `../src`

Only packaging-related changes; the algorithm code is unchanged.

| File | Change |
|---|---|
| `dots.py`, `gaussian_diffusion.py` | `from src.X` → relative imports; `functorch` → `torch.func` via `_compat.py` (falls back to `functorch` on PyTorch < 2.0) |
| `pruning.py` | Replaces `cdt.utils.R.launch_R_script` with a small built-in launcher (drops the heavy `cdt` dependency) and raises a clear `RNotFoundError` if R/`mgcv` is missing |
| `r_scripts/cam_pruning.R` | `source("src/pruning_R_files/...")` → `source("{R_DIR}/...")` so it works from any working directory, not just the repo root |
| `r_scripts/` | Only the 4 R files the pruning step uses (`cam_discovery.R` is not needed) |

If you change `../src`, mirror the change here (or later make the root code import from this package).

## Local check

```bash
cd package
python -m pip install build twine
python -m build                 # creates dist/*.whl and dist/*.tar.gz
twine check dist/*
pip install "dist/dots_causal-0.1.0-py3-none-any.whl[test]"
pytest tests                    # R-dependent tests are skipped if Rscript is absent
python examples/demo.py         # full demo (needs R + mgcv)
```

## Release

1. Bump `__version__` in `src/dots_causal/__init__.py`.
2. Try TestPyPI first: `twine upload --repository testpypi dist/*`, then
   `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ dots-causal`.
3. Upload to PyPI: `twine upload dist/*` (use an API token from your PyPI account,
   or set up [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) from GitHub Actions).

The name `dots-causal` was free on PyPI at the time of writing (`dots` and `pydots` are taken).
To rename, change `name` in `pyproject.toml` (and optionally the `dots_causal` import package).
