"""Python front-end for the all_retrieval C++/CUDA extension."""

import torch

from . import _C

__all__ = ["add"]


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise ``a + b``. Runs on CUDA if the inputs are CUDA tensors."""
    return _C.add(a, b)
