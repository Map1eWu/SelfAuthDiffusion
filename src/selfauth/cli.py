"""Command-line utilities that do not hide experiment protocol choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from selfauth.config import build_pipeline, generation_kwargs, inversion_kwargs
from selfauth.locator import TrainableLocator
from selfauth.watermark import sample_message_bits


def _generate(args: argparse.Namespace) -> None:
    config, pipeline = build_pipeline(args.config, args.device)
    generation = generation_kwargs(config)
    if args.unwatermarked:
        generated = pipeline.generate_unwatermarked(
            args.prompt,
            generation_seed=args.generation_seed,
            generation_kwargs=generation,
        )
    else:
        if args.latent_seed is None or args.payload_seed is None:
            raise ValueError("watermarked generation requires --latent-seed and --payload-seed")
        generated = pipeline.generate(
            args.prompt,
            latent_seed=args.latent_seed,
            payload_seed=args.payload_seed,
            generation_kwargs=generation,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    generated.image.save(output)
    metadata = {
        "image": str(output),
        "prompt": args.prompt,
        "latent_seed": generated.latent_seed,
        "payload_seed": generated.payload_seed,
        "payload": generated.payload,
        "watermarked": generated.watermarked,
        "generation_seed": args.generation_seed if args.unwatermarked else None,
        "config": str(Path(args.config).resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _locator(args, pipeline):
    if args.checkpoint:
        return TrainableLocator.from_checkpoint(args.checkpoint, pipeline.adapter, device=args.device)
    return None


def _authenticate(args: argparse.Namespace) -> None:
    config, pipeline = build_pipeline(args.config, args.device)
    expected = (
        sample_message_bits(pipeline.codec.message_length, args.payload_seed).tolist()
        if args.payload_seed is not None
        else None
    )
    image = Image.open(args.image).convert("RGB")
    result = pipeline.authenticate(
        image,
        latent_seed=args.latent_seed,
        expected_payload=expected,
        locator=_locator(args, pipeline),
        inversion_kwargs=inversion_kwargs(config),
    )
    output = {
        "decoded_bits": result.decoded.bits,
        "provisional_bits": result.provisional.bits,
        "bit_accuracy": result.bit_accuracy,
        "detection_score": result.detection_score,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


def _localize(args: argparse.Namespace) -> None:
    config, pipeline = build_pipeline(args.config, args.device)
    image = Image.open(args.image).convert("RGB")
    result = pipeline.authenticate(
        image, latent_seed=args.latent_seed, inversion_kwargs=inversion_kwargs(config),
        locator=_locator(args, pipeline),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((result.mask.astype(np.uint8) * 255), mode="L").save(output)
    np.save(output.with_suffix(".score.npy"), result.localization_score)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="selfauth")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--config", required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--latent-seed", type=int)
    generate.add_argument("--payload-seed", type=int)
    generate.add_argument("--unwatermarked", action="store_true")
    generate.add_argument("--generation-seed", type=int, default=20260721)
    generate.add_argument("--device", default="cuda")
    generate.set_defaults(function=_generate)

    authenticate = commands.add_parser("authenticate")
    authenticate.add_argument("--config", required=True)
    authenticate.add_argument("--image", required=True)
    authenticate.add_argument("--latent-seed", type=int, required=True)
    authenticate.add_argument("--payload-seed", type=int)
    authenticate.add_argument("--checkpoint", help="use TA for rectified decoding")
    authenticate.add_argument("--device", default="cuda")
    authenticate.set_defaults(function=_authenticate)

    localize = commands.add_parser("localize")
    localize.add_argument("--config", required=True)
    localize.add_argument("--image", required=True)
    localize.add_argument("--output", required=True)
    localize.add_argument("--latent-seed", type=int, required=True)
    localize.add_argument("--checkpoint", help="optional trainable DVRD checkpoint")
    localize.add_argument("--device", default="cuda")
    localize.set_defaults(function=_localize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
