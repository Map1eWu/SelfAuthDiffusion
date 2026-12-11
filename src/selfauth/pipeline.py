"""End-to-end generation, authentication, detection, and localization API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from PIL import Image

from selfauth.localization import resize_score, threshold_score, train_free_score
from selfauth.watermark import SwapCodec, SwapDecodeResult, sample_message_bits


class DiffusionAdapter(Protocol):
    latent_channels: int

    def generate(self, prompt: str, initial_latent: torch.Tensor, **kwargs) -> Image.Image: ...

    def invert(self, image: Image.Image | torch.Tensor, **kwargs) -> torch.Tensor: ...


@dataclass(frozen=True)
class GenerationRecord:
    image: Image.Image
    payload: list[int] | None
    latent_seed: int | None
    payload_seed: int | None
    watermarked: bool


@dataclass(frozen=True)
class AuthenticationRecord:
    decoded: SwapDecodeResult
    bit_accuracy: float | None
    detection_score: float
    inverted_latent: torch.Tensor
    provisional: SwapDecodeResult
    localization_score: np.ndarray
    mask: np.ndarray


class SelfAuthenticatingPipeline:
    """Model-independent orchestration around a diffusion adapter."""

    def __init__(
        self,
        adapter: DiffusionAdapter,
        sigma_map: str | Path | np.ndarray,
        *,
        message_length: int = 256,
        smooth_sigma: float = 2.0,
        threshold: float = 0.29,
        residual_clip: float = 4.0,
    ) -> None:
        self.adapter = adapter
        self.smooth_sigma = smooth_sigma
        self.threshold = threshold
        self.residual_clip = residual_clip
        self.codec = SwapCodec(message_length)
        self.sigma_map = (
            np.load(sigma_map).astype(np.float32)
            if isinstance(sigma_map, (str, Path))
            else np.asarray(sigma_map, dtype=np.float32)
        )

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        return self.adapter.latent_channels, 64, 64

    def generate(
        self,
        prompt: str,
        *,
        latent_seed: int,
        payload_seed: int,
        generation_kwargs: dict | None = None,
    ) -> GenerationRecord:
        payload = sample_message_bits(self.codec.message_length, payload_seed).tolist()
        template = torch.empty((1, *self.latent_shape))
        watermarked = self.codec.embed(template, payload, latent_seed)
        image = self.adapter.generate(prompt, watermarked, **(generation_kwargs or {}))
        return GenerationRecord(image, payload, int(latent_seed), int(payload_seed), True)

    def generate_unwatermarked(
        self,
        prompt: str,
        *,
        generation_seed: int,
        generation_kwargs: dict | None = None,
    ) -> GenerationRecord:
        generator = torch.Generator(device="cpu").manual_seed(int(generation_seed))
        latent = torch.randn((1, *self.latent_shape), generator=generator, dtype=torch.float32)
        image = self.adapter.generate(prompt, latent, **(generation_kwargs or {}))
        return GenerationRecord(image, None, None, None, False)

    def authenticate(
        self,
        image: Image.Image | torch.Tensor,
        *,
        latent_seed: int,
        expected_payload: list[int] | None = None,
        inversion_kwargs: dict | None = None,
        position_weight: np.ndarray | None = None,
        locator=None,
    ) -> AuthenticationRecord:
        inverted = self.adapter.invert(image, **(inversion_kwargs or {}))
        return self.decode_and_localize(
            inverted, latent_seed=latent_seed, expected_payload=expected_payload,
            position_weight=position_weight, locator=locator,
        )

    def decode_and_localize(
        self, inverted: torch.Tensor, *, latent_seed: int,
        expected_payload: list[int] | None = None, position_weight: np.ndarray | None = None,
        locator=None,
    ) -> AuthenticationRecord:
        """Recover the provisional payload, localize and rectify on one inversion."""
        provisional = self.codec.decode(inverted, latent_seed, sigma_map=self.sigma_map,
                                        position_weight=position_weight)
        reference = self.authenticated_reference(inverted, provisional.bits, latent_seed)
        if locator is None:
            native_score = train_free_score(inverted, reference, smooth_sigma=self.smooth_sigma)
            score = resize_score(native_score, 512)
            probability = torch.from_numpy(score)
            mask = threshold_score(score, self.threshold)
        else:
            score = locator.score(inverted, reference, residual_clip=self.residual_clip)
            probability = torch.from_numpy(score).sigmoid()
            mask = score >= 0.0
        # Match the evaluation pipeline: pool continuous probabilities, never binary masks.
        pooled = torch.nn.functional.adaptive_avg_pool2d(
            probability[None, None], inverted.shape[-2:]
        )[0, 0]
        clean = 1.0 - pooled.clamp(0, 1)
        if position_weight is not None:
            clean = clean * torch.as_tensor(position_weight).clamp(0, 1)
        decoded = self.codec.decode(inverted, latent_seed, sigma_map=self.sigma_map,
                                    position_weight=clean)
        accuracy = None
        if expected_payload is not None:
            if len(expected_payload) != self.codec.message_length:
                raise ValueError("expected payload length differs from codec")
            accuracy = float(np.mean(np.asarray(decoded.bits) == np.asarray(expected_payload)))
        signed_score = float(provisional.normalized_scores.mean().item())
        if expected_payload is not None:
            signed_score = provisional.verification_score(expected_payload)
        return AuthenticationRecord(decoded, accuracy, signed_score, inverted, provisional, score, mask)

    def localize_train_free(
        self,
        inverted_latent: torch.Tensor,
        *,
        latent_seed: int,
        provisional_bits: list[int],
        smooth_sigma: float = 2.0,
        threshold: float = 0.29,
        output_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        template = torch.empty(
            (1, *self.latent_shape), device=inverted_latent.device, dtype=inverted_latent.dtype
        )
        reference = self.codec.embed(template, provisional_bits, latent_seed)
        score = train_free_score(inverted_latent, reference, smooth_sigma=smooth_sigma)
        score = resize_score(score, output_size)
        return score, threshold_score(score, threshold)

    def authenticated_reference(
        self,
        inverted_latent: torch.Tensor,
        provisional_bits: list[int],
        latent_seed: int,
    ) -> torch.Tensor:
        template = torch.empty(
            (1, *self.latent_shape), device=inverted_latent.device, dtype=inverted_latent.dtype
        )
        return self.codec.embed(template, provisional_bits, latent_seed)
