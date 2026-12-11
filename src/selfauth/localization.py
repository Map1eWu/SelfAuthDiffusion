"""Training-free latent mismatch localization."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from scipy.ndimage import gaussian_filter


def train_free_score(
    inverted_latent: torch.Tensor,
    authenticated_reference: torch.Tensor,
    *,
    smooth_sigma: float = 2.0,
) -> np.ndarray:
    """Return a normalized 2-D mismatch score in ``[0, 1]``."""
    if inverted_latent.shape != authenticated_reference.shape:
        raise ValueError("inverted_latent and authenticated_reference shapes differ")
    if inverted_latent.ndim != 4 or inverted_latent.shape[0] != 1:
        raise ValueError("latents must have shape (1, C, H, W)")
    observed = inverted_latent[0].detach().float().cpu().numpy()
    reference = authenticated_reference[0].detach().float().cpu().numpy()
    mismatch = (np.sign(observed) != np.sign(reference)).astype(np.float32)
    amplitude = np.abs(reference).astype(np.float32)
    score = (amplitude * mismatch).sum(axis=0) / (amplitude.sum(axis=0) + 1e-9)
    if smooth_sigma > 0:
        score = gaussian_filter(score, sigma=float(smooth_sigma), mode="nearest")
    return score.astype(np.float32)


def threshold_score(score: np.ndarray, tau: float = 0.29) -> np.ndarray:
    return np.asarray(score, dtype=np.float32) >= float(tau)


def resize_score(score: np.ndarray, size: int = 512) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(score, dtype=np.float32))[None, None]
    resized = functional.interpolate(
        tensor, size=(int(size), int(size)), mode="bilinear", align_corners=False
    )
    return resized[0, 0].numpy()
