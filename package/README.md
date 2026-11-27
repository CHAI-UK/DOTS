# dots-causal

**DOTS (Diffusion Ordered Temporal Structure)**: causal structure learning from time series.

This package accompanies the paper
["Causal Ordering for Structure Learning from Time Series"](https://openreview.net/forum?id=hWuTzqggSd),
published in *Transactions on Machine Learning Research* (2025).

## Installation

```bash
pip install dots-causal
```

### Requirement: R with `mgcv`

The final pruning step of DOTS (CAM pruning) is run in R. You need:

1. R installed, with `Rscript` on your `PATH` ([CRAN](https://cran.r-project.org/)).
2. The `mgcv` R package:

   ```bash
   Rscript -e 'install.packages("mgcv", repos = "https://cloud.r-project.org")'
   ```

If R or `mgcv` is missing, `DOTS.fit` raises `dots_causal.RNotFoundError` with instructions.

A GPU is used automatically when PyTorch detects CUDA; otherwise DOTS runs on CPU.

## Quick start

DOTS takes *lagged* data: one column per variable per lag
(e.g. `X1_lag0, X2_lag0, X1_lag1, X2_lag1`, ...), with variables ordered within each lag.

```python
import pandas as pd
from dots_causal import DOTS

data_lagged = pd.read_csv("samples_lagged.csv")   # columns: X1_lag0, X2_lag0, X3_lag0, X1_lag1, ...
nb_vars = 3
nb_nodes = data_lagged.shape[1]
nb_lags = nb_nodes // nb_vars

model = DOTS(nb_nodes)
adj = model.fit(data_lagged.to_numpy(), nb_timesteps=nb_lags, nb_variables=nb_vars)

adj_df = pd.DataFrame(adj, columns=data_lagged.columns, index=data_lagged.columns)
```

`adj[i, j] == 1` means an estimated edge from node `i` to node `j`.

### Evaluating against a known graph

```python
from dots_causal import perform_eval, read_json

graphs_true = read_json("graphs_true.json")
print(perform_eval(graphs_true, adj_df, data.columns))
```

See [`examples/demo.py`](examples/demo.py) for a full runnable example using the data in the
[DOTS repository](https://github.com/chai-uk/dots).

## Replicating experiments

Use the [TSCD Benchmark](https://chai-uk.github.io/tscd-benchmark/) to replicate the paper's results end to end.

## Citation

```bibtex
@article{sanchez2025causal,
  title={Causal Ordering for Structure Learning from Time Series},
  author={Pedro Sanchez and Damian Machlanski and Steven McDonagh and Sotirios A. Tsaftaris},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2025},
  url={https://openreview.net/forum?id=hWuTzqggSd}
}
```

## License

MIT
