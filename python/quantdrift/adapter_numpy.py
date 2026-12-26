from __future__ import annotations

from typing import Any

import numpy as np

from .runtime import QuantDriftRuntime, RuntimeConfig


def tiled_matmul(left: Any, right: Any, *, config: RuntimeConfig | None = None) -> np.ndarray:
    """Run one NumPy matmul through a fresh QuantDrift runtime."""
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.ndim != 2 or right_array.ndim != 2:
        raise ValueError("both inputs must be two-dimensional")
    if left_array.shape[1] != right_array.shape[0]:
        raise ValueError("matrix inner dimensions do not match")
    runtime = QuantDriftRuntime(left_array.shape[0], right_array.shape[1], config)
    return runtime.matmul(left_array, right_array)


__all__ = ["tiled_matmul"]
