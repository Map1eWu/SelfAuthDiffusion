"""Stable Diffusion 2.1 generation and deterministic DDIM inversion adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image


def _backward_ddim(
    latent: torch.Tensor,
    alpha_t: torch.Tensor,
    alpha_next: torch.Tensor,
    predicted_noise: torch.Tensor,
) -> torch.Tensor:
    return alpha_next.sqrt() * (
        (alpha_t.rsqrt() - alpha_next.rsqrt()) * latent
        + ((alpha_next.reciprocal() - 1).sqrt() - (alpha_t.reciprocal() - 1).sqrt())
        * predicted_noise
    ) + latent


class SD21Adapter:
    """Thin wrapper around diffusers with the paper's empty-prompt inversion."""

    latent_channels = 4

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
    ) -> "SD21Adapter":
        try:
            from diffusers import DDIMScheduler, StableDiffusionPipeline
        except ImportError as error:
            raise ImportError("Install selfauth-diffusion[diffusion] to use SD2.1") from error
        pipeline = StableDiffusionPipeline.from_pretrained(
            model,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
        pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
        pipeline = pipeline.to(device)
        return cls(pipeline)

    @property
    def device(self) -> torch.device:
        return self.pipeline._execution_device

    def generate(
        self,
        prompt: str,
        initial_latent: torch.Tensor,
        *,
        steps: int = 50,
        guidance_scale: float = 7.5,
    ) -> Image.Image:
        result = self.pipeline(
            prompt,
            latents=initial_latent.to(
                device=self.device, dtype=self.pipeline.text_encoder.dtype
            ),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            height=512,
            width=512,
        )
        return result.images[0]

    def image_to_latent(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, Image.Image):
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        image = image.to(device=self.device, dtype=self.pipeline.vae.dtype)
        encoded = self.pipeline.vae.encode(image).latent_dist.mode()
        return encoded * self.pipeline.vae.config.scaling_factor

    @torch.inference_mode()
    def decode_latent_score(self, latent: torch.Tensor) -> torch.Tensor:
        scaling = float(self.pipeline.vae.config.scaling_factor)
        decoded = self.pipeline.vae.decode((latent / scaling).to(self.pipeline.vae.dtype)).sample
        return decoded.mean(dim=1, keepdim=True).float()

    def _text_embedding(self, prompt: str) -> torch.Tensor:
        tokenizer, encoder = self.pipeline.tokenizer, self.pipeline.text_encoder
        ids = tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids
        return encoder(ids.to(self.device))[0]

    @torch.inference_mode()
    def invert(
        self,
        image: Image.Image | torch.Tensor,
        *,
        steps: int = 50,
        prompt: str = "",
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Invert an image using the deterministic DDIM update used in the paper."""
        return self._ddim_pass(self.image_to_latent(image), steps, prompt, guidance_scale, invert=True)

    @torch.inference_mode()
    def regenerate(self, image: Image.Image) -> Image.Image:
        """One empty-prompt DDIM inversion and reconstruction for the SD attack."""
        noise = self.invert(image, steps=50, prompt="", guidance_scale=1.0)
        latent = self._ddim_pass(noise, 50, "", 7.5, invert=False)
        pixels = self.pipeline.vae.decode(latent / self.pipeline.vae.config.scaling_factor).sample
        pixels = pixels[0].float().clamp(-1, 1).add(1).mul(127.5)
        return Image.fromarray(pixels.round().byte().permute(1, 2, 0).cpu().numpy())

    def _ddim_pass(self, latent, steps, prompt, guidance_scale, *, invert):
        scheduler = self.pipeline.scheduler
        scheduler.set_timesteps(int(steps), device=self.device)
        timesteps = scheduler.timesteps.to(self.device)
        embedding = self._text_embedding(prompt)
        guided = guidance_scale > 1.0
        if guided:
            embedding = torch.cat((self._text_embedding(""), embedding), dim=0)

        step_size = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
        for timestep in (reversed(timesteps) if invert else timesteps):
            model_input = torch.cat((latent, latent), dim=0) if guided else latent
            model_input = scheduler.scale_model_input(model_input, timestep)
            prediction = self.pipeline.unet(
                model_input, timestep, encoder_hidden_states=embedding
            ).sample
            if guided:
                unconditioned, conditioned = prediction.chunk(2)
                prediction = unconditioned + guidance_scale * (conditioned - unconditioned)
            previous = int(timestep) - step_size
            alpha_t = (
                scheduler.alphas_cumprod[previous]
                if previous >= 0
                else getattr(scheduler, "final_alpha_cumprod", scheduler.alphas_cumprod[0])
            )
            alpha_next = scheduler.alphas_cumprod[timestep]
            if not invert:
                alpha_t, alpha_next = alpha_next, alpha_t
            latent = _backward_ddim(latent, alpha_t, alpha_next, prediction)
        return latent
