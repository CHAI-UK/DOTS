# Changelog

All notable changes to `dots-causal`. The code used for the paper is the
[`tmlr-2025`](https://github.com/chai-uk/dots/tree/tmlr-2025) release.

## Unreleased

### Changed
- **No more R dependency.** The CAM pruning step is now a pure-Python port of the R/`mgcv`
  implementation (`dots_causal.gam`): the same thin plate regression spline basis (including
  `mgcv`'s knot subsampling for more than 2000 points, with R's random number generator
  reproduced exactly), sum-to-zero constraints, GCV smoothing parameter selection and the
  Wood (2013) p-values used by `summary.gam`. `scipy` is now a direct dependency.
- On 96 synthetic datasets (264 tested terms, 150-4999 samples, 1-5 parents) the Python
  pruning made the same keep/drop decision as R for every term at cutoffs 0.001, 0.01 and
  0.05, and the median relative difference in p-values is below 1e-5. The GCV optimum is
  the same as `mgcv`'s in 79 of 96 models and lower in 8. In the remaining 9, at least one
  term is reduced to a straight line; in the case checked, `mgcv`'s reported fit differs
  from the exact fit at its own smoothing parameters (verified in 50-digit arithmetic).
  On the demo data, Python and R prune the DOTS candidate graph identically.
- A covariate with fewer unique values than basis functions (e.g. binary) is now fitted
  with a smaller, unpenalised basis; the R version stopped with an error.

### Removed
- `RNotFoundError` and the bundled R scripts. The R scripts are kept in `tests/r_reference/`
  to compare the Python port with R when R is available.

## 0.2.0

### Changed (breaking)
- `DOTS` now takes the raw time series instead of pre-lagged data, and builds the lagged
  variables itself. The new interface is `graph = DOTS(max_lag=1).fit(data)`:
  - `DOTS(...)` no longer takes `n_nodes`; the network is created in `fit`, sized to the data.
    All `DOTS` arguments are keyword-only, so 0.1.0-style `DOTS(n_nodes)` raises an error.
  - `fit(X)` takes a DataFrame or array of shape (time steps, variables) and no other
    arguments. `nb_timesteps` / `nb_variables` are derived from `max_lag`; `nb_orderings`
    and `inst_const` became the `n_orderings` and `allow_instantaneous` constructor
    arguments. The temporal constraint is always applied.
  - `fit` returns a pandas DataFrame indexed by the lagged variable names
    (`<name>_lag0`, `<name>_lag1`, ...), also stored as `adjacency_`.
  - Each `fit` builds a fresh network, so calling `fit` again starts from scratch.
- `DiffBase(...)` no longer takes `n_nodes` either; its array-based `fit` builds the network.

Lagging matches the layout of the paper's demo data exactly (`make_lagged(samples, 1)`
reproduces `samples_lagged.csv`), so with the default options the method is unchanged.

### Added
- `max_lag`, `voting_threshold` (fraction of orderings an edge must agree with; default 0.0
  keeps the published behaviour), `normalize` (standardise the data, default True) and
  `allow_instantaneous` arguments for `DOTS`.
- `pruning_cutoff` argument (default 0.001, as before) for the p-value threshold of the
  pruning step; also available on `DiffBase`.
- `make_lagged(data, max_lag)` to build the lagged data DOTS uses.
- `perform_eval` infers the variable names from the graph when `cols` is omitted, and
  supports variable names containing underscores.
- `random_state` argument for `DOTS` (and `DiffBase`). When set, the PyTorch, NumPy and
  `random` global RNGs are seeded at the start of `fit` (before the network is created), so
  repeated runs with the same seed give identical results (on the same hardware; GPU runs
  may still differ slightly). The default `None` leaves the RNGs untouched.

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
