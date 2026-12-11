"""Distribution-preserving structural watermark and deployment key schedule."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

DecodeMode = Literal["sum", "invvar", "llr"]


@dataclass(frozen=True)
class ImageSeeds:
    latent: int
    payload: int


class KeySchedule:
    """Derive domain-separated per-image seeds from a deployment key."""

    VERSION = b"selfauth-diffusion/v1"

    def __init__(self, secret_key: bytes) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key must contain at least 128 bits")
        self._key = bytes(secret_key)

    def _derive(self, label: bytes, image_id: str | bytes) -> int:
        identifier = image_id.encode("utf-8") if isinstance(image_id, str) else bytes(image_id)
        message = b"\x00".join((self.VERSION, label, identifier))
        digest = hmac.new(self._key, message, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF

    def for_image(self, image_id: str | bytes) -> ImageSeeds:
        return ImageSeeds(
            latent=self._derive(b"latent", image_id),
            payload=self._derive(b"payload", image_id),
        )


@dataclass(frozen=True)
class Pairing:
    original: torch.Tensor
    positive_indices: torch.Tensor
    negative_indices: torch.Tensor
    key_stream: torch.Tensor


@dataclass(frozen=True)
class SwapDecodeResult:
    bits: list[int]
    scores: torch.Tensor
    normalized_scores: torch.Tensor

    def verification_score(self, claimed_bits) -> float:
        """Mean normalized bit evidence aligned to the registered claim."""
        claim = torch.as_tensor(claimed_bits, dtype=self.normalized_scores.dtype,
                                device=self.normalized_scores.device)
        if claim.shape != self.normalized_scores.shape or not torch.all((claim == 0) | (claim == 1)):
            raise ValueError("expected one binary claim per decoded bit")
        return ((2 * claim - 1) * self.normalized_scores).mean().item()


class SwapCodec:
    """Deterministic swap codec for one latent tensor at a time."""

    def __init__(self, message_length: int = 256) -> None:
        if message_length <= 0:
            raise ValueError("message_length must be positive")
        self.message_length = int(message_length)
        self._cache: dict[tuple[int, int, int, int], Pairing] = {}

    def pairing(self, seed: int, shape: tuple[int, int, int]) -> Pairing:
        channels, height, width = (int(value) for value in shape)
        key = (int(seed), channels, height, width)
        if key in self._cache:
            return self._cache[key]

        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        original = torch.randn(channels, height, width, generator=generator, dtype=torch.float32)
        flat = original.flatten()
        positive = torch.nonzero(flat > 0, as_tuple=True)[0]
        negative = torch.nonzero(flat <= 0, as_tuple=True)[0]
        positive = positive[torch.argsort(flat[positive], descending=True)]
        negative = negative[torch.argsort(flat[negative])]

        pair_count = min(positive.numel(), negative.numel())
        positive, negative = positive[:pair_count], negative[:pair_count]
        permutation = torch.randperm(pair_count, generator=generator)
        positive, negative = positive[permutation], negative[permutation]
        key_stream = torch.randint(0, 2, (pair_count,), generator=generator)

        pairs_per_bit = pair_count // self.message_length
        if pairs_per_bit == 0:
            raise ValueError(
                f"latent has only {pair_count} pairs for {self.message_length} payload bits"
            )
        used = pairs_per_bit * self.message_length
        result = Pairing(
            original=original,
            positive_indices=positive[:used].view(self.message_length, pairs_per_bit),
            negative_indices=negative[:used].view(self.message_length, pairs_per_bit),
            key_stream=key_stream[:used].view(self.message_length, pairs_per_bit),
        )
        self._cache[key] = result
        return result

    def embed(self, latent_template: torch.Tensor, bits: list[int], seed: int) -> torch.Tensor:
        """Embed bits while preserving the exact original latent-value multiset."""
        if latent_template.ndim != 4 or latent_template.shape[0] != 1:
            raise ValueError("latent_template must have shape (1, C, H, W)")
        if len(bits) != self.message_length:
            raise ValueError(f"expected {self.message_length} bits, got {len(bits)}")
        bit_tensor = torch.as_tensor(bits, dtype=torch.long).view(-1, 1)
        if torch.any((bit_tensor != 0) & (bit_tensor != 1)):
            raise ValueError("payload bits must be 0 or 1")

        pairing = self.pairing(seed, tuple(latent_template.shape[1:]))
        flat = pairing.original.flatten().clone()
        orientation = pairing.key_stream ^ (1 - bit_tensor)
        swap = orientation.bool().flatten()
        first = pairing.positive_indices.flatten()[swap]
        second = pairing.negative_indices.flatten()[swap]
        temporary = flat[first].clone()
        flat[first] = flat[second]
        flat[second] = temporary
        return flat.view_as(pairing.original).unsqueeze(0).to(
            device=latent_template.device, dtype=latent_template.dtype
        )

    def decode(
        self,
        inverted_latent: torch.Tensor,
        seed: int,
        *,
        mode: DecodeMode = "llr",
        sigma_map: np.ndarray | torch.Tensor | None = None,
        per_image_scale: bool = False,
        position_weight: np.ndarray | torch.Tensor | None = None,
    ) -> SwapDecodeResult:
        """Decode payload bits with equal, inverse-variance, or matched-LLR weights."""
        if inverted_latent.ndim != 4 or inverted_latent.shape[0] != 1:
            raise ValueError("inverted_latent must have shape (1, C, H, W)")
        if mode not in {"sum", "invvar", "llr"}:
            raise ValueError(f"unsupported decode mode: {mode}")
        if mode != "sum" and sigma_map is None:
            raise ValueError(f"{mode} decoding requires sigma_map")

        shape = tuple(int(value) for value in inverted_latent.shape[1:])
        pairing = self.pairing(seed, shape)
        flat = inverted_latent[0].detach().float().cpu().flatten()
        first, second = pairing.positive_indices, pairing.negative_indices
        differences = flat[first] - flat[second]
        signed = differences * (1.0 - 2.0 * pairing.key_stream.float())
        original = pairing.original.flatten()
        margin = original[first] - original[second]

        if mode == "sum":
            weights = torch.ones_like(signed)
        else:
            sigma = torch.as_tensor(sigma_map, dtype=torch.float32)
            if tuple(sigma.shape) != shape:
                raise ValueError(f"sigma_map must have shape {shape}, got {tuple(sigma.shape)}")
            variance_map = sigma.clamp_min(1e-3).square().flatten()
            variance = variance_map[first] + variance_map[second]
            if per_image_scale:
                scale = (flat.square().mean() - 1.0).clamp_min(1e-4) / variance_map.mean()
                variance = variance * scale
            weights = variance.reciprocal() if mode == "invvar" else margin / variance

        if position_weight is not None:
            spatial = torch.as_tensor(position_weight, dtype=torch.float32)
            if tuple(spatial.shape) == shape[1:]:
                spatial = spatial.unsqueeze(0).expand(shape[0], -1, -1)
            if tuple(spatial.shape) != shape:
                raise ValueError(
                    "position_weight must have shape "
                    f"{shape[1:]} or {shape}, got {tuple(spatial.shape)}"
                )
            flattened = spatial.flatten().clamp(0.0, 1.0)
            weights = weights * (flattened[first] + flattened[second]) / 2.0

        scores = (weights * signed).sum(dim=1)
        expected_magnitude = (weights * margin).sum(dim=1).clamp_min(1e-12)
        normalized = scores / expected_magnitude
        return SwapDecodeResult(
            bits=(scores >= 0).long().tolist(),
            scores=scores,
            normalized_scores=normalized,
        )


def sample_message_bits(
    length: int,
    seed: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sample a payload without mutating global random state."""
    target = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randint(0, 2, (int(length),), generator=generator, device="cpu").to(target)
