"""Compatibility shims.

`functorch` was merged into PyTorch as `torch.func` (PyTorch >= 2.0).
Prefer `torch.func` and fall back to the standalone `functorch` package
for older PyTorch installs.
"""
try:
    from torch.func import vmap, jacrev, jacfwd
except ImportError:  # pragma: no cover - PyTorch < 2.0
    from functorch import vmap, jacrev, jacfwd

__all__ = ["vmap", "jacrev", "jacfwd"]
