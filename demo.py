import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from dots_causal import DOTS, perform_eval, read_json

# load data (one column per variable, rows in time order)
data = pd.read_csv("./data/samples.csv")

# learn the causal graph (DOTS creates the lagged variables itself)
graph = DOTS(max_lag=1, random_state=0).fit(data)
print(graph)

# evaluate against the ground truth
graphs_true = read_json("./data/graphs_true.json")
result = perform_eval(graphs_true, graph)
print(result)
