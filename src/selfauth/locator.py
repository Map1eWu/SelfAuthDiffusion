"""DVRD model, checkpoint loading, transfer initialization, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_checkpoint(path: str | Path) -> dict:
    """Load a regular PyTorch checkpoint or inference-only safetensors file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint file does not exist: {source}")
    if source.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as error:
            raise ImportError("safetensors checkpoints require the diffusion extra") from error
        return {"model_state_dict": load_file(str(source), device="cpu")}
    return torch.load(source, map_location="cpu", weights_only=True)


def _block(input_channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(output_channels, output_channels, 3, padding=1),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
    )


class DVRDUNet(nn.Module):
    def __init__(self, latent_channels: int = 4) -> None:
        super().__init__()
        input_channels, output_channels = 2 * latent_channels, latent_channels
        self.encoder1 = _block(input_channels, 64)
        self.encoder2 = _block(64, 128)
        self.encoder3 = _block(128, 256)
        self.encoder4 = _block(256, 512)
        self.encoder5 = _block(512, 1024)
        self.pool = nn.MaxPool2d(2, 2)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, 2)
        self.decoder4 = _block(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.decoder3 = _block(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.decoder2 = _block(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.decoder1 = _block(128, 64)
        self.final_conv = nn.Conv2d(64, output_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(inputs)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        e5 = self.encoder5(self.pool(e4))
        d4 = self.decoder4(torch.cat((self.upconv4(e5), e4), dim=1))
        d3 = self.decoder3(torch.cat((self.upconv3(d4), e3), dim=1))
        d2 = self.decoder2(torch.cat((self.upconv2(d3), e2), dim=1))
        d1 = self.decoder1(torch.cat((self.upconv1(d2), e1), dim=1))
        return self.final_conv(d1)


def build_replay_feature(
    inverted_latent: torch.Tensor,
    authenticated_reference: torch.Tensor,
    residual_clip: float = 4.0,
) -> torch.Tensor:
    if inverted_latent.shape != authenticated_reference.shape:
        raise ValueError("latent and reference shapes differ")
    mismatch = (
        torch.sign(inverted_latent.float()) != torch.sign(authenticated_reference.float())
    ).float()
    residual = mismatch * torch.abs(inverted_latent.float() - authenticated_reference.float())
    return torch.cat((mismatch, residual.clamp(0.0, residual_clip) / residual_clip), dim=1)


def transfer_sd2_to_flux(
    checkpoint: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[DVRDUNet, dict[str, object]]:
    """Initialize the 16-channel FLUX locator from a trained SD2 locator."""
    payload = load_checkpoint(checkpoint)
    source = payload.get("model_state_dict", payload)
    model = DVRDUNet(16)
    target = model.state_dict()
    copied: list[str] = []
    for key, value in source.items():
        if key in target and target[key].shape == value.shape:
            target[key] = value
            copied.append(key)
    first = source["encoder1.0.weight"].float()
    final = source["final_conv.weight"].float()
    if tuple(first.shape[1:]) != (8, 3, 3) or tuple(final.shape) != (4, 64, 1, 1):
        raise ValueError("checkpoint is not a compatible 4-channel SD2 DVRD model")
    target["encoder1.0.weight"] = first.repeat(1, 4, 1, 1) / 4.0
    target["encoder1.0.bias"] = source["encoder1.0.bias"]
    target["final_conv.weight"] = final.repeat(4, 1, 1, 1)
    target["final_conv.bias"] = source["final_conv.bias"].float().repeat(4)
    model.load_state_dict(target, strict=True)
    report = {
        "source_epoch": payload.get("epoch"),
        "copied_exact_keys": len(copied),
        "source_key_count": len(source),
        "first_layer_init": "repeat_4_and_divide_4",
        "last_layer_init": "repeat_4",
    }
    return model.to(device), report


class TrainableLocator:
    def __init__(self, model: DVRDUNet, adapter) -> None:
        self.model = model.eval()
        self.adapter = adapter

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        adapter,
        *,
        device: str | torch.device = "cuda",
    ) -> "TrainableLocator":
        payload = load_checkpoint(checkpoint)
        state = payload.get("model_state_dict", payload)
        input_channels = int(state["encoder1.0.weight"].shape[1])
        if input_channels not in (8, 32):
            raise ValueError(f"unsupported locator input channels: {input_channels}")
        model = DVRDUNet(input_channels // 2)
        model.load_state_dict(state, strict=True)
        return cls(model.to(device), adapter)

    @torch.inference_mode()
    def score(
        self,
        inverted_latent: torch.Tensor,
        authenticated_reference: torch.Tensor,
        *,
        residual_clip: float = 4.0,
    ) -> np.ndarray:
        feature = build_replay_feature(
            inverted_latent, authenticated_reference, residual_clip=residual_clip
        )
        refined = self.model(feature.float())
        score = self.adapter.decode_latent_score(refined)[0, 0]
        if not torch.isfinite(score).all():
            raise FloatingPointError("trainable localization produced non-finite scores")
        return score.detach().cpu().numpy().astype(np.float32)
