from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RuntimeConfig:
    tile_size: int = 64
    epsilon_high: float = 0.05
    epsilon_low: float = 0.01
    promote_after: int = 3
    demote_after: int = 10


def _native_runtime():
    try:
        from ._native import PyRuntime
    except ImportError as exc:  # pragma: no cover - exercised in source checkouts
        raise ImportError(
            "QuantDrift's native extension is not installed; run `maturin develop --features python`"
        ) from exc
    return PyRuntime


class QuantDriftRuntime:
    """Stateful NumPy adapter around the native tiled runtime."""

    def __init__(self, rows: int, cols: int, config: RuntimeConfig | None = None) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.config = config or RuntimeConfig()
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        native = _native_runtime()
        self._runtime = native(
            self.rows,
            self.cols,
            self.config.tile_size,
            self.config.epsilon_high,
            self.config.epsilon_low,
            self.config.promote_after,
            self.config.demote_after,
        )

    def matmul(self, left: Any, right: Any) -> np.ndarray:
        left_array = _as_matrix(left, "left")
        right_array = _as_matrix(right, "right")
        if left_array.shape[0] != self.rows or right_array.shape[1] != self.cols:
            raise ValueError("matrix shape does not match this runtime")
        if left_array.shape[1] != right_array.shape[0]:
            raise ValueError("matrix inner dimensions do not match")
        return np.asarray(self._runtime.matmul(left_array, right_array), dtype=np.float32)

    run = matmul

    @property
    def steps(self) -> int:
        return int(self._runtime.steps)

    @property
    def fp32_tiles(self) -> int:
        return int(self._runtime.fp32_tiles)

    @property
    def int8_tiles(self) -> int:
        return int(self._runtime.int8_tiles)

    def save_trace(self, path: str) -> None:
        self._runtime.save_qlog(path)


def _as_matrix(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} matrix must be two-dimensional")
    return np.ascontiguousarray(array)
