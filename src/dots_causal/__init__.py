"""DOTS: Diffusion Ordered Temporal Structure.

Causal structure learning from time series, as described in
"Causal Ordering for Structure Learning from Time Series" (TMLR 2025).
"""
from .dots import DOTS, DiffBase
from .eval_utils import perform_eval, read_json
from .pruning import RNotFoundError
from .utils import apply_temporal_constraint, make_lagged

__version__ = "0.2.0"

__all__ = [
    "DOTS",
    "DiffBase",
    "perform_eval",
    "read_json",
    "apply_temporal_constraint",
    "make_lagged",
    "RNotFoundError",
    "__version__",
]
