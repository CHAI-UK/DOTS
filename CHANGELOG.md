# Changelog

All notable changes to `dots-causal`. The code used for the paper is the
[`tmlr-2025`](https://github.com/chai-uk/dots/tree/tmlr-2025) release.

## Unreleased

### Added
- `random_state` argument for `DOTS` (and `DiffBase`). When set, the PyTorch, NumPy and
  `random` global RNGs are seeded when the model is created and at the start of `fit`, so
  repeated runs with the same seed give identical results (on the same hardware; GPU runs
  may still differ slightly). The default `None` keeps the behaviour of 0.1.0.

### Fixed
- `fit` no longer crashes with `UnboundLocalError` when training ends before the first
  validation checkpoint (`epochs <= 310`). The final-epoch weights are used and a warning
  is raised.
- Calling `fit` twice on the same instance no longer crashes: the best validation loss is
  now reset at the start of each training run, instead of carrying over from the previous one.

Results of runs that worked in 0.1.0 with the default settings are unaffected.

## 0.1.0

First PyPI release. Same method as the `tmlr-2025` paper code; packaging changes only
(package-relative imports, `torch.func` instead of `functorch`, a built-in R launcher
instead of `cdt`, and R helper paths that work from any directory).
