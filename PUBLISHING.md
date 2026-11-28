# Publishing `dots-causal` to PyPI

The package lives in `src/dots_causal/` and is configured by `pyproject.toml` at the repository root.

The code used for the paper is frozen in the `tmlr-2025` tag. Releases from `main` may diverge from it;
note any change that affects results in the release notes.

## Local check

```bash
python -m pip install build twine
python -m build                 # creates dist/*.whl and dist/*.tar.gz
twine check dist/*
pip install "dist/dots_causal-<version>-py3-none-any.whl[test]"
pytest tests                    # R-dependent tests are skipped if Rscript is absent
python demo.py                  # full demo (needs R + mgcv)
```

## Release

1. Bump `__version__` in `src/dots_causal/__init__.py`.
2. Try TestPyPI first: `twine upload --repository testpypi dist/*`, then
   `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ dots-causal`.
3. Upload to PyPI: `twine upload dist/*` (use an API token from your PyPI account,
   or set up [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) from GitHub Actions).
4. Tag the release in git (e.g. `v0.1.0`) so each PyPI version maps to a commit.

`0.1.0` is intended to match the paper code: compared with the `tmlr-2025` tag it only changes
packaging (relative imports, `torch.func` instead of `functorch`, a built-in R launcher instead of
`cdt`, and R helper paths that work from any directory).

The name `dots-causal` was free on PyPI at the time of writing (`dots` and `pydots` are taken).
To rename, change `name` in `pyproject.toml` (and optionally the `dots_causal` import package).
