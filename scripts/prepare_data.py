#!/usr/bin/env python3
"""Prepare locator samples or the registered two-fold FLUX split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from selfauth.training import save_dual_reference_sample, save_single_reference_sample


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _tensor(base: Path, value: str) -> torch.Tensor:
    result = torch.from_numpy(np.asarray(np.load(_resolve(base, value), allow_pickle=False)))
    return result.unsqueeze(0) if result.ndim == 3 else result


def build_samples(args: argparse.Namespace) -> None:
    base = args.manifest.expanduser().resolve().parent
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("sample manifest is empty")
    if (args.crossfit_split is None) != (args.fold is None):
        raise ValueError("--crossfit-split and --fold must be passed together")
    if args.crossfit_split is not None:
        split = json.loads(args.crossfit_split.read_text(encoding="utf-8"))
        allowed = set(split[f"fold{args.fold}"][f"{args.partition}_prompt_indices"])
        rows = [row for row in rows if int(row["prompt_index"]) in allowed]
        if not rows:
            raise ValueError("cross-fit filtering selected no rows")
    samples = args.output / "samples"
    for index, row in enumerate(rows):
        destination = samples / f"{row.get('name', f'{index:08d}')}.npz"
        dual_fields = {
            "oracle_inverted",
            "replay_inverted",
            "oracle_reference",
            "replay_reference",
        }
        if dual_fields & row.keys():
            required = dual_fields | {"target_latent", "mask512"}
            missing = sorted(required - row.keys())
            if missing:
                raise ValueError(f"row {index} is missing dual-reference fields: {missing}")
            save_dual_reference_sample(
                destination,
                oracle_inverted=_tensor(base, row["oracle_inverted"]),
                replay_inverted=_tensor(base, row["replay_inverted"]),
                oracle_reference=_tensor(base, row["oracle_reference"]),
                replay_reference=_tensor(base, row["replay_reference"]),
                target_latent=_tensor(base, row["target_latent"]),
                mask512=np.load(_resolve(base, row["mask512"]), allow_pickle=False),
            )
        else:
            required = {"inverted", "reference", "target_latent", "mask512"}
            missing = sorted(required - row.keys())
            if missing:
                raise ValueError(f"row {index} is missing single-reference fields: {missing}")
            save_single_reference_sample(
                destination,
                inverted=_tensor(base, row["inverted"]),
                reference=_tensor(base, row["reference"]),
                target_latent=_tensor(base, row["target_latent"]),
                mask512=np.load(_resolve(base, row["mask512"]), allow_pickle=False),
            )
        print(json.dumps({"completed": index + 1, "total": len(rows)}), flush=True)


def make_crossfit_split(args: argparse.Namespace) -> None:
    if args.num != 400:
        raise ValueError("the submitted FLUX protocol uses exactly 400 base prompts")
    if not (0 < args.calibration_count < args.num // 2):
        raise ValueError("calibration count must be between zero and the fold size")
    half = args.num // 2
    lower = list(range(args.prompt_start, args.prompt_start + half))
    upper = list(range(args.prompt_start + half, args.prompt_start + args.num))
    calibration = args.calibration_count
    split = {
        "protocol": "two_fold_prompt_crossfit",
        "fold0": {
            "train_prompt_indices": lower[:-calibration],
            "calibration_prompt_indices": lower[-calibration:],
            "test_prompt_indices": upper,
        },
        "fold1": {
            "train_prompt_indices": upper[calibration:],
            "calibration_prompt_indices": upper[:calibration],
            "test_prompt_indices": lower,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    samples = commands.add_parser("samples", help="convert aligned arrays to locator NPZ files")
    samples.add_argument("--manifest", type=Path, required=True)
    samples.add_argument("--output", type=Path, required=True)
    samples.add_argument("--crossfit-split", type=Path)
    samples.add_argument("--fold", type=int, choices=(0, 1))
    samples.add_argument("--partition", choices=("train", "calibration", "test"), default="train")
    samples.set_defaults(function=build_samples)
    crossfit = commands.add_parser("crossfit", help="create the registered FLUX prompt split")
    crossfit.add_argument("--prompt-start", type=int, default=7000)
    crossfit.add_argument("--num", type=int, default=400)
    crossfit.add_argument("--calibration-count", type=int, default=20)
    crossfit.add_argument("--output", type=Path, required=True)
    crossfit.set_defaults(function=make_crossfit_split)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
