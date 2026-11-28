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
pytest tests                    # comparisons against R are skipped if R + mgcv are absent
python demo.py                  # full demo
```

## Release (GitHub Actions + Trusted Publishing)

Releases are uploaded by `.github/workflows/publish.yml`. It builds the package, tests the built
wheel (with R + `mgcv` installed, so the Python pruning is also checked against R), and uploads using PyPI Trusted Publishing, so no API tokens are stored.

### One-time setup

1. **PyPI:** log in at https://pypi.org, go to *Your account → Publishing → Add a new pending publisher*,
   and enter:
   - PyPI project name: `dots-causal`
   - Owner: `CHAI-UK` · Repository name: `DOTS`
   - Workflow name: `publish.yml` · Environment name: `pypi`
2. **TestPyPI:** the same at https://test.pypi.org (a separate account), with environment name `testpypi`.
3. **GitHub (optional, recommended):** in the repo's *Settings → Environments*, create `pypi` and add
   yourself as a required reviewer, so every PyPI upload waits for a click.

### Each release

1. Bump `__version__` in `src/dots_causal/__init__.py` (merged to `main`).
2. **TestPyPI dry run:** *Actions → Publish to PyPI → Run workflow* on `main`. Then check:
   `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ dots-causal`
3. **PyPI:** create a GitHub release with a new tag `v<version>` (e.g. `v0.1.0`) on `main`
   and publish it. The workflow refuses to upload if the tag doesn't match `__version__`.

A version number can only be uploaded once to each index; to retry after a problem, bump the version.

`0.1.0` is intended to match the paper code: compared with the `tmlr-2025` tag it only changes
packaging (relative imports, `torch.func` instead of `functorch`, a built-in R launcher instead of
`cdt`, and R helper paths that work from any directory).

The name `dots-causal` was free on PyPI at the time of writing (`dots` and `pydots` are taken).
To rename, change `name` in `pyproject.toml` (and optionally the `dots_causal` import package).
