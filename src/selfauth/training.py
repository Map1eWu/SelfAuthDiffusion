"""Dataset, sample serialization, and objectives for the trainable locator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset


def discover_samples(roots: list[str | Path]) -> list[Path]:
    samples: list[Path] = []
    for root in roots:
        samples.extend(sorted((Path(root) / "samples").glob("*.npz")))
    if not samples:
        raise RuntimeError("no NPZ samples found below the provided roots")
    return samples


def _feature(item: np.lib.npyio.NpzFile, prefix: str, residual_clip: float) -> np.ndarray:
    stem = f"{prefix}_" if prefix else ""
    sign = item[f"{stem}sign"].astype(np.float32)
    residual = np.clip(item[f"{stem}residual"].astype(np.float32), 0, residual_clip)
    return np.concatenate((sign, residual / residual_clip), axis=0)


class LocatorDataset(Dataset):
    """Read either single-reference stage-1 or dual-reference stage-2 samples."""

    def __init__(self, paths: list[Path], residual_clip: float = 4.0) -> None:
        self.paths = paths
        self.residual_clip = float(residual_clip)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, object]:
        path = self.paths[index]
        with np.load(path) as item:
            dual = "replay_sign" in item.files
            result: dict[str, object] = {
                "target": torch.from_numpy(item["target"].astype(np.float32)),
                "name": path.name,
                "dual": dual,
            }
            if dual:
                result["oracle"] = torch.from_numpy(_feature(item, "oracle", self.residual_clip))
                result["replay"] = torch.from_numpy(_feature(item, "replay", self.residual_clip))
                mask = np.unpackbits(item["mask512"], count=512 * 512).reshape(1, 512, 512)
            else:
                result["feature"] = torch.from_numpy(_feature(item, "", self.residual_clip))
                if "mask512" in item.files:
                    mask = np.unpackbits(item["mask512"], count=512 * 512).reshape(
                        1, 512, 512
                    )
                else:
                    mask = item["mask64"].astype(np.float32)
                    if mask.ndim == 2:
                        mask = mask[None]
            result["mask"] = torch.from_numpy(mask.astype(np.float32))
            return result


def latent_components(
    inverted: torch.Tensor,
    reference: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    if inverted.shape != reference.shape or inverted.ndim != 4 or inverted.shape[0] != 1:
        raise ValueError("inverted and reference must share shape (1, C, H, W)")
    mismatch = (torch.sign(inverted.float()) != torch.sign(reference.float())).float()
    residual = mismatch * torch.abs(inverted.float() - reference.float())
    return (
        mismatch[0].detach().cpu().numpy().astype(np.float32),
        residual[0].detach().cpu().numpy().astype(np.float32),
    )


def _target_array(target_latent: torch.Tensor) -> np.ndarray:
    target = target_latent.detach().float().cpu().numpy()
    if target.ndim == 4 and target.shape[0] == 1:
        target = target[0]
    if target.ndim != 3:
        raise ValueError(
            "target_latent must have shape (C, H, W) or (1, C, H, W), "
            f"got {target.shape}"
        )
    return target


def save_single_reference_sample(
    output: str | Path,
    *,
    inverted: torch.Tensor,
    reference: torch.Tensor,
    target_latent: torch.Tensor,
    mask512: np.ndarray,
) -> None:
    """Write one stage-1 record consumed by :class:`LocatorDataset`."""
    sign, residual = latent_components(inverted, reference)
    target = _target_array(target_latent)
    mask = np.asarray(mask512, dtype=bool)
    if mask.shape == (1, 512, 512):
        mask = mask[0]
    if mask.shape != (512, 512):
        raise ValueError(
            f"mask512 must have shape (512, 512) or (1, 512, 512), got {mask.shape}"
        )
    mask64 = functional.interpolate(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        size=(64, 64),
        mode="nearest",
    )[0].numpy()
    if mask64.shape == (64, 64):
        mask64 = mask64[None]
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        sign=sign.astype(np.float16),
        residual=residual.astype(np.float16),
        target=target.astype(np.float16),
        mask64=mask64.astype(np.float16),
        mask512=np.packbits(mask.reshape(-1).astype(np.uint8)),
    )


def save_dual_reference_sample(
    output: str | Path,
    *,
    oracle_inverted: torch.Tensor,
    replay_inverted: torch.Tensor,
    oracle_reference: torch.Tensor,
    replay_reference: torch.Tensor,
    target_latent: torch.Tensor,
    mask512: np.ndarray,
) -> None:
    oracle_sign, oracle_residual = latent_components(oracle_inverted, oracle_reference)
    replay_sign, replay_residual = latent_components(replay_inverted, replay_reference)
    mask = np.asarray(mask512, dtype=bool)
    if mask.shape != (512, 512):
        raise ValueError(f"mask512 must have shape (512, 512), got {mask.shape}")
    target = _target_array(target_latent)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        oracle_sign=oracle_sign.astype(np.float16),
        oracle_residual=oracle_residual.astype(np.float16),
        replay_sign=replay_sign.astype(np.float16),
        replay_residual=replay_residual.astype(np.float16),
        target=target.astype(np.float16),
        mask512=np.packbits(mask.reshape(-1).astype(np.uint8)),
    )


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dimensions = tuple(range(1, probability.ndim))
    numerator = 2 * (probability * target).sum(dimensions) + 1
    denominator = probability.sum(dimensions) + target.sum(dimensions) + 1
    return (1 - numerator / denominator).mean()


def decoded_supervision(
    predicted_latent: torch.Tensor,
    target_latent: torch.Tensor,
    mask: torch.Tensor,
    vae,
) -> dict[str, torch.Tensor]:
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
    shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    logits = vae.decode((predicted_latent / scaling + shift).to(vae.dtype)).sample.mean(
        dim=1, keepdim=True
    ).float()
    if logits.shape[-2:] != mask.shape[-2:]:
        mask = functional.interpolate(mask, size=logits.shape[-2:], mode="nearest")
    return {
        "latent": functional.mse_loss(predicted_latent, target_latent),
        "bce": functional.binary_cross_entropy_with_logits(logits, mask),
        "dice": soft_dice_loss(logits, mask),
        "logits": logits,
    }
