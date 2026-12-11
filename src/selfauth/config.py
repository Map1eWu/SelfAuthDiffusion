"""Configuration loading with relative asset path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def build_pipeline(config_path: str | Path, device: str = "cuda"):
    """Construct the configured diffusion adapter and self-authentication pipeline."""
    import torch

    from selfauth.pipeline import SelfAuthenticatingPipeline

    config = load_config(config_path)
    family = config["model"]["family"]
    model = config["model"]["pretrained"]
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    if family == "sd21":
        from selfauth.diffusion.sd21 import SD21Adapter

        adapter = SD21Adapter.from_pretrained(model, device=device, dtype=dtype)
    elif family == "flux":
        from selfauth.diffusion.flux import FluxAdapter

        adapter = FluxAdapter.from_pretrained(model, device=device, dtype=dtype)
    else:
        raise ValueError(f"unsupported model family: {family}")
    pipeline = SelfAuthenticatingPipeline(
        adapter,
        config["watermark"]["sigma_map"],
        message_length=int(config["watermark"]["message_length"]),
        smooth_sigma=config["localization"]["train_free"]["smooth_sigma"],
        threshold=config["localization"]["train_free"]["threshold"],
        residual_clip=config["localization"]["trainable"]["residual_clip"],
    )
    return config, pipeline


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    includes = config.pop("include", [])
    if isinstance(includes, (str, Path)):
        includes = [includes]
    merged: dict[str, Any] = {}
    for include in includes:
        include_path = Path(include)
        if not include_path.is_absolute():
            include_path = config_path.parent / include_path
        included = yaml.safe_load(include_path.read_text(encoding="utf-8"))
        if not isinstance(included, dict):
            raise ValueError(f"included configuration must be a mapping: {include_path}")
        _merge(merged, included)
    config = _merge(merged, config)
    if config.get("model", {}).get("family") == "sd21":
        for stage in ("generation", "inversion"):
            if config[stage]["scheduler"] != "DDIMScheduler":
                raise ValueError(f"SD2.1 {stage} requires DDIMScheduler")
    sigma = config.get("watermark", {}).get("sigma_map")
    if sigma and not Path(sigma).is_absolute():
        # Configs live in <repo>/configs; assets live in <repo>/assets.
        config["watermark"]["sigma_map"] = str((config_path.parent.parent / sigma).resolve())
    return config


def generation_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Return the adapter arguments shared by every generation entry point."""
    settings = config["generation"]
    return {
        "steps": int(settings["steps"]),
        "guidance_scale": float(settings["guidance_scale"]),
    }


def inversion_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Return family-aware inversion arguments without leaking unsupported keys."""
    settings = config["inversion"]
    result: dict[str, Any] = {
        "steps": int(settings["steps"]),
        "prompt": str(settings.get("prompt", "")),
        "guidance_scale": float(settings.get("guidance_scale", 1.0)),
    }
    if config["model"]["family"] == "flux":
        result["gamma"] = float(settings.get("gamma", 0.0))
    return result
