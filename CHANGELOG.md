# Changelog

All notable changes to `dots-causal`. The code used for the paper is the
[`tmlr-2025`](https://github.com/chai-uk/dots/tree/tmlr-2025) release.

## Unreleased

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
