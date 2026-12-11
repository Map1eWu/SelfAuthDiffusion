"""Streaming element-wise inversion-error calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def calibration_error(inverted: torch.Tensor, original: torch.Tensor) -> np.ndarray:
    """Return ``z_hat - z_T`` as a CPU float64 array without a batch axis."""
    if inverted.shape != original.shape or inverted.ndim != 4 or inverted.shape[0] != 1:
        raise ValueError("inverted and original must share shape (1, C, H, W)")
    return (inverted.detach().float().cpu() - original.detach().float().cpu())[0].numpy().astype(
        np.float64
    )


@dataclass
class ElementwiseMoments:
    """Welford accumulator with O(C*H*W) memory."""

    count: int
    mean: np.ndarray
    m2: np.ndarray

    @classmethod
    def zeros(cls, shape: tuple[int, int, int]) -> "ElementwiseMoments":
        return cls(0, np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64))

    def update(self, sample: np.ndarray) -> None:
        value = np.asarray(sample, dtype=np.float64)
        if value.shape != self.mean.shape:
            raise ValueError(f"expected sample shape {self.mean.shape}, got {value.shape}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def sigma(self, ddof: int = 1) -> np.ndarray:
        if self.count <= ddof:
            raise ValueError(f"need more than {ddof} samples, got {self.count}")
        return np.sqrt(self.m2 / (self.count - ddof))

    def save(self, path: str | Path, ddof: int = 1) -> None:
        np.save(path, self.sigma(ddof=ddof).astype(np.float32))
