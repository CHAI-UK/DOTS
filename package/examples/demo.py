"""Package version of the repository's demo.py.

Run from the repository root after `pip install ./package`:
    python package/examples/demo.py
"""
import warnings
from pathlib import Path

import pandas as pd

from dots_causal import DOTS, perform_eval, read_json

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parents[2] / "data"

# load data
data = pd.read_csv(DATA / "samples.csv")
data_lagged = pd.read_csv(DATA / "samples_lagged.csv")

nb_vars = data.shape[1]
nb_nodes = data_lagged.shape[1]
nb_lags = nb_nodes // nb_vars

# train DOTS
dots = DOTS(nb_nodes)
adj = dots.fit(data_lagged.to_numpy(), nb_timesteps=nb_lags, nb_variables=nb_vars)

df_adj = pd.DataFrame(adj, columns=data_lagged.columns, index=data_lagged.columns)

# evaluate against ground truth
graphs_true = read_json(DATA / "graphs_true.json")
result = perform_eval(graphs_true, df_adj, data.columns)
print(result)
