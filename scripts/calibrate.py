#!/usr/bin/env python3
"""Calibrate an element-wise inversion sigma map with the current swap pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from selfauth.calibration import ElementwiseMoments, calibration_error
from selfauth.config import generation_kwargs, inversion_kwargs, load_config
from selfauth.pipeline import SelfAuthenticatingPipeline
from selfauth.diffusion.flux import FluxAdapter
from selfauth.diffusion.sd21 import SD21Adapter
from selfauth.watermark import sample_message_bits


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num", type=int, default=10000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def prompt_texts(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    flattened = [entry[0] if isinstance(entry, list) else entry for entry in payload]
    return [str(entry["text"] if isinstance(entry, dict) else entry) for entry in flattened]


def main() -> None:
    args = arguments()
    config = load_config(args.config)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    family, model = config["model"]["family"], config["model"]["pretrained"]
    adapter = (
        SD21Adapter.from_pretrained(model, device=args.device, dtype=dtype)
        if family == "sd21"
        else FluxAdapter.from_pretrained(model, device=args.device, dtype=dtype)
    )
    pipeline = SelfAuthenticatingPipeline(
        adapter,
        # The pipeline requires a map for authentication, but calibration only
        # uses generation/inversion. A correctly shaped placeholder is explicit.
        np.ones((adapter.latent_channels, 64, 64), dtype=np.float32),
        message_length=int(config["watermark"]["message_length"]),
    )
    prompts = prompt_texts(args.prompts)
    if args.start < 0 or args.num <= 1:
        raise ValueError("--start must be non-negative and --num must exceed one for sample sigma")
    stop = args.start + args.num
    if stop > len(prompts):
        raise ValueError(f"requested prompt range [{args.start}, {stop}) exceeds {len(prompts)}")
    moments = ElementwiseMoments.zeros(pipeline.latent_shape)
    sign_agreement = np.zeros(pipeline.latent_shape, dtype=np.float64)
    payload_base = int(config["watermark"]["payload_seed"])
    watermark_base = int(config["watermark"]["watermark_seed"])
    for prompt_index in range(args.start, stop):
        latent_seed = watermark_base + prompt_index
        payload = sample_message_bits(
            pipeline.codec.message_length, payload_base + prompt_index
        ).tolist()
        template = torch.empty((1, *pipeline.latent_shape), device=args.device, dtype=dtype)
        original = pipeline.codec.embed(template, payload, latent_seed)
        image = adapter.generate(prompts[prompt_index], original, **generation_kwargs(config))
        inverted = adapter.invert(image, **inversion_kwargs(config))
        moments.update(calibration_error(inverted, original))
        source = original[0].detach().float().cpu().numpy()
        recovered = inverted[0].detach().float().cpu().numpy()
        sign_agreement += np.sign(source) == np.sign(recovered)
        if moments.count % 200 == 0:
            print(json.dumps({"processed": moments.count}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, moments.sigma(ddof=1).astype(np.float32))
    np.save(args.output.with_name(args.output.stem + "_sign_rate.npy"), (
        sign_agreement / moments.count
    ).astype(np.float32))
    manifest = {
        "model_family": family,
        "count": moments.count,
        "prompt_start": args.start,
        "ddof": 1,
        "error": "inverted_latent - embedded_initial_latent",
        "shape": list(pipeline.latent_shape),
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
