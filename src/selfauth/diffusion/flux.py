"""FLUX.1-schnell generation and controlled forward-ODE inversion."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image


class FluxAdapter:
    """Paper-compatible FLUX wrapper operating on unpacked 16x64x64 latents."""

    latent_channels = 16
    image_size = 512

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        local_files_only: bool = False,
    ) -> "FluxAdapter":
        try:
            from diffusers import FluxPipeline
        except ImportError as error:
            raise ImportError("Install selfauth-diffusion[diffusion] to use FLUX") from error
        pipeline = FluxPipeline.from_pretrained(
            model, torch_dtype=dtype, local_files_only=local_files_only
        ).to(device)
        return cls(pipeline)

    @property
    def device(self) -> torch.device:
        return self.pipeline._execution_device

    @staticmethod
    def pack(latents: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = latents.shape
        return (
            latents.view(batch, channels, height // 2, 2, width // 2, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, (height // 2) * (width // 2), channels * 4)
        )

    @staticmethod
    def unpack(packed: torch.Tensor, height: int = 64, width: int = 64) -> torch.Tensor:
        batch, _patches, packed_channels = packed.shape
        return (
            packed.view(batch, height // 2, width // 2, packed_channels // 4, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, packed_channels // 4, height, width)
        )

    def _image_ids(self, dtype: torch.dtype) -> torch.Tensor:
        return self.pipeline._prepare_latent_image_ids(  # noqa: SLF001
            1, 64, 64, self.device, dtype
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        initial_latent: torch.Tensor,
        *,
        steps: int = 5,
        guidance_scale: float = 3.5,
    ) -> Image.Image:
        if tuple(initial_latent.shape) != (1, 16, 64, 64):
            raise ValueError("FLUX initial_latent must have shape (1, 16, 64, 64)")
        pipe = self.pipeline
        prompt_embeds, pooled, text_ids = pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )
        packed = self.pack(initial_latent.to(self.device, dtype=prompt_embeds.dtype))
        image_ids = self._image_ids(prompt_embeds.dtype)
        pipe.scheduler.set_timesteps(int(steps), device=self.device)
        guidance = (
            torch.full((1,), float(guidance_scale), device=self.device, dtype=torch.float32)
            if pipe.transformer.config.guidance_embeds
            else None
        )
        for timestep in pipe.scheduler.timesteps:
            prediction = pipe.transformer(
                hidden_states=packed,
                timestep=timestep.expand(1).to(packed.dtype) / 1000,
                guidance=guidance,
                encoder_hidden_states=prompt_embeds,
                pooled_projections=pooled,
                txt_ids=text_ids,
                img_ids=image_ids,
                return_dict=False,
            )[0]
            packed = pipe.scheduler.step(prediction, timestep, packed, return_dict=False)[0]
        latent = self.unpack(packed)
        latent = latent / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
        decoded = pipe.vae.decode(latent, return_dict=False)[0]
        array = (decoded / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        return Image.fromarray(np.round(array * 255).astype(np.uint8), mode="RGB")

    def _encode_image(self, image: Image.Image | torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        try:
            from diffusers.image_processor import VaeImageProcessor
        except ImportError as error:
            raise ImportError("Install selfauth-diffusion[diffusion] to use FLUX") from error
        processor = VaeImageProcessor(vae_scale_factor=8)
        tensor = processor.preprocess(image=image, height=512, width=512).to(
            device=self.device, dtype=dtype
        )
        encoded = self.pipeline.vae.encode(tensor).latent_dist.sample()
        config = self.pipeline.vae.config
        return (encoded - config.shift_factor) * config.scaling_factor

    @torch.inference_mode()
    def decode_latent_score(self, latent: torch.Tensor) -> torch.Tensor:
        config = self.pipeline.vae.config
        decoded = self.pipeline.vae.decode(
            (latent / float(config.scaling_factor) + float(config.shift_factor)).to(
                self.pipeline.vae.dtype
            )
        ).sample
        return decoded.mean(dim=1, keepdim=True).float()

    @torch.inference_mode()
    def invert(
        self,
        image: Image.Image | torch.Tensor,
        *,
        steps: int = 5,
        prompt: str = "",
        guidance_scale: float = 3.5,
        gamma: float = 0.0,
    ) -> torch.Tensor:
        """Run the controlled forward ODE and return an unpacked latent."""
        pipe = self.pipeline
        dtype = next(pipe.transformer.parameters()).dtype
        image_latent = self._encode_image(image, dtype)
        packed = self.pack(image_latent)
        image_ids = self._image_ids(dtype)
        requested_sigmas = np.linspace(1.0, 1.0 / int(steps), int(steps))
        pipe.scheduler.set_timesteps(
            sigmas=requested_sigmas, device=self.device, mu=0.0
        )
        # FlowMatchEulerDiscreteScheduler appends its terminal sigma. The
        # research inversion integrates over the scheduler-returned sequence,
        # not merely the requested input array.
        sigmas = pipe.scheduler.sigmas.to(self.device)
        prompt_embeds, pooled, text_ids = pipe.encode_prompt(
            prompt=prompt, prompt_2=prompt, device=self.device
        )
        guidance = (
            torch.full((1,), float(guidance_scale), device=self.device, dtype=torch.float32)
            if pipe.transformer.config.guidance_embeds
            else None
        )
        trajectory = packed
        target_noise = torch.randn_like(trajectory)
        for index in range(len(sigmas) - 1):
            time = torch.tensor(index / len(sigmas), dtype=trajectory.dtype, device=self.device)
            unconditional = pipe.transformer(
                hidden_states=trajectory,
                timestep=time.expand(1),
                guidance=guidance,
                pooled_projections=pooled,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=image_ids,
                return_dict=False,
            )[0]
            conditional = (target_noise - trajectory) / (1 - time)
            vector_field = unconditional + float(gamma) * (conditional - unconditional)
            trajectory = trajectory + vector_field * (sigmas[index] - sigmas[index + 1])
        return self.unpack(trajectory)
