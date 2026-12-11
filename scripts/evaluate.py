#!/usr/bin/env python3
"""Evaluate payload recovery, edited-image localization and Proposed inference time."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
from PIL import Image

from selfauth.attacks import apply_global_degradation, attack_seed
from selfauth.config import build_pipeline, generation_kwargs, inversion_kwargs
from selfauth.locator import TrainableLocator
from selfauth.metrics import localization_metrics
from selfauth.verification import summarize_verification
from selfauth.watermark import sample_message_bits


def load_prompts(path):
    entries = json.loads(path.read_text())
    flattened = [entry[0] if isinstance(entry, list) else entry for entry in entries]
    return [str(entry["text"] if isinstance(entry, dict) else entry) for entry in flattened]


def load_locator(checkpoint, pipeline, device):
    if checkpoint:
        return TrainableLocator.from_checkpoint(checkpoint, pipeline.adapter, device=device)
    return None


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def recovery_sources(pipeline, prompts, indices, config, multi_negative):
    """Stream registered images with one-record lookahead for other-user trials."""
    gen = generation_kwargs(config)
    def generate(i):
        return pipeline.generate(prompts[i], latent_seed=config["watermark"]["watermark_seed"] + i,
                                 payload_seed=config["watermark"]["payload_seed"] + i,
                                 generation_kwargs=gen)

    if not multi_negative:
        for i in indices:
            yield i, generate(i), None, None, None
        return

    first = current = generate(indices[0])
    for i in indices:
        following = i + 1 if i < indices[-1] else indices[0]
        other = first if following == indices[0] else generate(following)
        plain = pipeline.generate_unwatermarked(prompts[i], generation_seed=20260721 + i,
                                                generation_kwargs=gen)
        yield i, current, plain.image, following, other.image
        current = other


def recovery_attack(image, name, strength, seed, adapter):
    if name == "clean":
        return image
    if name == "sd_empty_prompt_regeneration":
        return adapter.regenerate(image)
    return apply_global_degradation(image, name, strength, seed=seed)


def verification_scores(pipeline, source, result, wrong_message, negative_images, inv):
    key = source.latent_seed
    wrong = pipeline.codec.decode(result.inverted_latent, key + 1000003, sigma_map=pipeline.sigma_map)
    scores = dict(positive=result.detection_score, wrong_key=wrong.verification_score(source.payload),
                  wrong_message=result.provisional.verification_score(wrong_message))
    for category, image in negative_images.items():
        latent = pipeline.adapter.invert(image, **inv)
        decoded = pipeline.codec.decode(latent, key, sigma_map=pipeline.sigma_map)
        scores[category] = decoded.verification_score(source.payload)
    return scores


def evaluate_recovery(args):
    prompts = load_prompts(args.prompts)
    if args.start < 0 or args.num < 1 or args.start + args.num > len(prompts):
        raise ValueError("requested prompt range is outside the prompt dataset")
    if args.multi_negative and args.num < 2:
        raise ValueError("--multi-negative requires at least two records for other-user trials")
    config, pipeline = build_pipeline(args.config, args.device)
    locator = load_locator(args.checkpoint, pipeline, args.device)
    attacks = config["attacks"]["recovery"] if args.attacks else {}
    if attacks and config["model"]["family"] != "sd21":
        raise ValueError("the nine-attack recovery protocol uses SD2.1; use configs/sd21.yaml")
    args.output.mkdir(parents=True, exist_ok=True)
    scores = defaultdict(list)
    verification = defaultdict(dict)
    indices = range(args.start, args.start + args.num)
    inv = inversion_kwargs(config)
    sources = recovery_sources(pipeline, prompts, indices, config, args.multi_negative)
    with (args.output / "recovery.jsonl").open("w") as output:
        for index, source, plain, other_index, other in sources:
            if args.multi_negative:
                wrong_message = sample_message_bits(pipeline.codec.message_length, source.payload_seed + 2000003)
            for name, strength in [("clean", None), *attacks.items()]:
                seed = None
                if name not in ("clean", "sd_empty_prompt_regeneration"):
                    seed = attack_seed(config["attacks"]["random_seeds"]["registered_global_attack"],
                                       "shared_all_methods_v1", name, strength, index)
                image = recovery_attack(source.image, name, strength, seed, pipeline.adapter)
                result = pipeline.authenticate(image, latent_seed=source.latent_seed, expected_payload=source.payload,
                                               locator=locator, inversion_kwargs=inv)
                scores[name].append(result.bit_accuracy)
                row = dict(prompt_index=index, condition=name, strength=strength, attack_seed=seed,
                           latent_seed=source.latent_seed, payload_seed=source.payload_seed, bitacc=result.bit_accuracy)
                if args.multi_negative:
                    negatives = {category: recovery_attack(img, name, strength, seed, pipeline.adapter)
                                 for category, img in (("no_watermark", plain), ("other_user", other))}
                    measured = verification_scores(pipeline, source, result, wrong_message, negatives, inv)
                    verification[name][index] = measured
                    row.update(other_prompt_index=other_index, verification_scores=measured)
                print(json.dumps(row), file=output)
    means = {name: mean(values) for name, values in scores.items()}
    summary = dict(images=args.num, branch="TA" if locator else "TF", bitacc=means)
    if attacks:
        summary["attack_avg_bitacc"] = mean(means[name] for name in attacks)
    if args.multi_negative:
        summary["verification"] = summarize_verification(verification)
    save_json(args.output / "summary.json", summary)


def localization_models(args, pipeline):
    """Resolve a single checkpoint or the two disjoint held-out FLUX folds."""
    if not any((args.checkpoint_fold0, args.checkpoint_fold1, args.crossfit_split)):
        return [load_locator(args.checkpoint, pipeline, args.device)], {}
    if args.checkpoint or not all((args.checkpoint_fold0, args.checkpoint_fold1, args.crossfit_split)):
        raise ValueError("cross-fitting requires exactly two fold checkpoints and their split")
    split = json.loads(args.crossfit_split.read_text())
    folds = {}
    for fold in (0, 1):
        for index in split[f"fold{fold}"]["test_prompt_indices"]:
            if index in folds:
                raise ValueError(f"duplicate test prompt {index} in split")
            folds[index] = fold
    models = [load_locator(path, pipeline, args.device)
              for path in (args.checkpoint_fold0, args.checkpoint_fold1)]
    return models, folds


def evaluate_localization(args):
    config, pipeline = build_pipeline(args.config, args.device)
    models, folds = localization_models(args, pipeline)
    attacks = config["attacks"]
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty localization manifest")
    groups = defaultdict(list)
    seen = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as output:
        for row in rows:
            index, editor, ratio = int(row["prompt_index"]), row["editor"], float(row["ratio"])
            if editor not in attacks["semantic_editors"] or ratio not in attacks["edit_ratios"]:
                raise ValueError(f"unsupported editor or target area ratio: {editor}, {ratio}")
            identity = (editor, ratio, index)
            if identity in seen:
                raise ValueError(f"duplicate localization input: {identity}")
            seen.add(identity)
            fold = folds[index] if folds else 0
            locator = models[fold]
            image = Image.open(args.manifest.parent / row["image"]).convert("RGB")
            mask = np.asarray(Image.open(args.manifest.parent / row["mask"]).convert("L")) > 127
            if image.size != (512, 512) or mask.shape != (512, 512) or not mask.any() or mask.all():
                raise ValueError(f"expected a 512x512 edited image with nontrivial mask: {identity}")
            payload_seed = row.get("payload_seed", config["watermark"]["payload_seed"] + index)
            payload = row.get("payload")
            if payload is None:
                payload = sample_message_bits(pipeline.codec.message_length, payload_seed).tolist()
            conditions = attacks["compound"] if args.degraded else {}
            for name, strength in [("clean", None), *conditions.items()]:
                edited = image
                seed = None
                if name != "clean":
                    seed = attack_seed(attacks["random_seeds"]["registered_global_attack"],
                                       "proposed", name, strength, index)
                    seed = row.get("degradation_seeds", {}).get(name, seed)
                    edited = apply_global_degradation(image, name, strength, seed=seed)
                result = pipeline.authenticate(edited, latent_seed=row["latent_seed"], locator=locator,
                                               expected_payload=payload, inversion_kwargs=inversion_kwargs(config))
                measured = localization_metrics(result.mask, mask, result.localization_score)
                metrics = {k: measured[k] for k in ("pixel_auroc", "iou", "pixel_f1")}
                metrics["bitacc"] = result.bit_accuracy
                groups[editor, ratio, name].append(metrics)
                print(json.dumps(dict(input=row, attack=name, strength=strength, seed=seed,
                                      fold=fold if folds else None, metrics=metrics)), file=output)
    cells = [dict(editor=ed, ratio=ratio, attack=name, n=len(values),
                  metrics={k: mean(v[k] for v in values) for k in values[0]})
             for (ed, ratio, name), values in groups.items()]
    summary = {"branch": "TA" if models[0] else "TF", "by_condition": cells}
    for label in ("clean", "degraded"):
        subset = [c["metrics"] for c in cells if (c["attack"] == "clean") == (label == "clean")]
        if subset:
            summary[label] = {k: mean(c[k] for c in subset) for k in subset[0]}
    save_json(args.output.with_suffix(".summary.json"), summary)


def synchronized_time(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device.startswith("mps"):
        torch.mps.synchronize()
    return time.perf_counter()


def evaluate_speed(args):
    if args.num < 1:
        raise ValueError("--num must be positive")
    branch = args.branch or ("ta" if args.checkpoint else "tf")
    if (branch in ("ta", "both")) != bool(args.checkpoint):
        raise ValueError("supply --checkpoint for TA or both branches; omit it for TF")
    config, pipeline = build_pipeline(args.config, args.device)
    locator = load_locator(args.checkpoint, pipeline, args.device)
    branches = {"tf": None, "ta": locator} if branch == "both" else {branch: locator}
    gen, inv = generation_kwargs(config), inversion_kwargs(config)
    rows = []
    for index in range(args.num):
        key = config["watermark"]["watermark_seed"] + index
        payload_seed = config["watermark"]["payload_seed"] + index
        start = synchronized_time(args.device)
        source = pipeline.generate(args.prompt, latent_seed=key, payload_seed=payload_seed,
                                   generation_kwargs=gen)
        generated = synchronized_time(args.device)
        latent = pipeline.adapter.invert(source.image, **inv)
        inverted = synchronized_time(args.device)
        for name, model in branches.items():
            t = synchronized_time(args.device)
            pipeline.decode_and_localize(latent, latent_seed=key, locator=model)
            decode_loc = synchronized_time(args.device) - t
            inversion = inverted - generated
            generation = generated - start
            rows.append(dict(index=index, branch=name, generation=generation, inversion=inversion,
                             decode_loc=decode_loc, verify=inversion + decode_loc,
                             e2e=generation + inversion + decode_loc))
    summary = {name: {k: mean(r[k] for r in rows if r["branch"] == name)
                      for k in ("generation", "inversion", "decode_loc", "verify", "e2e")}
               for name in branches}
    save_json(args.output, dict(unit="seconds per image", rows=rows, mean=summary))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", required=True)
    common.add_argument("--device", default="cuda")
    common.add_argument("--checkpoint", help="TA checkpoint (default: TF)")
    recovery = commands.add_parser("recovery", parents=[common])
    recovery.add_argument("--prompts", type=Path, required=True)
    recovery.add_argument("--output", type=Path, required=True)
    recovery.add_argument("--start", type=int, default=0)
    recovery.add_argument("--num", type=int, default=500)
    recovery.add_argument("--attacks", action="store_true", help="also evaluate the nine SD2.1 attacks")
    recovery.add_argument("--multi-negative", action="store_true",
                          help="also evaluate pooled detection AUC/TPR and four per-category AUCs")
    recovery.set_defaults(function=evaluate_recovery)
    localization = commands.add_parser("localization", parents=[common])
    localization.add_argument("--manifest", type=Path, required=True)
    localization.add_argument("--output", type=Path, required=True)
    localization.add_argument("--degraded", action="store_true", help="also apply each of four global distortions")
    localization.add_argument("--checkpoint-fold0")
    localization.add_argument("--checkpoint-fold1")
    localization.add_argument("--crossfit-split", type=Path)
    localization.set_defaults(function=evaluate_localization)
    speed = commands.add_parser("speed", parents=[common])
    speed.add_argument("--prompt", default="a photograph of a lighthouse at sunset")
    speed.add_argument("--num", type=int, default=100)
    speed.add_argument("--output", type=Path, required=True)
    speed.add_argument("--branch", choices=("tf", "ta", "both"))
    speed.set_defaults(function=evaluate_speed)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.function(args)
