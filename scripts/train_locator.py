#!/usr/bin/env python3
"""Train SD2 or FLUX DVRD locators from standardized NPZ samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
import yaml
from torch.utils.data import DataLoader

from selfauth.locator import DVRDUNet, load_checkpoint, transfer_sd2_to_flux
from selfauth.training import LocatorDataset, decoded_supervision, discover_samples


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/locator.yaml"))
    parser.add_argument("--profile", choices=("sd21_stage1", "sd21_stage2", "flux_crossfit"))
    parser.add_argument("--train-roots", nargs="+")
    parser.add_argument("--val-roots", nargs="+")
    parser.add_argument(
        "--validation-protocol",
        choices=("stage1", "stage2", "flux"),
        help="paper-specific validation, checkpoint-selection, and LR schedule",
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--latent-channels", type=int, choices=(4, 16))
    parser.add_argument(
        "--transfer-sd2",
        action="store_true",
        help="initialize a 16-channel FLUX locator from a 4-channel SD2 checkpoint",
    )
    parser.add_argument("--vae", help="SD2.1 model path or Hugging Face id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--residual-clip", type=float)
    parser.add_argument("--image-samples-per-batch", type=int)
    parser.add_argument("--lambda-latent", type=float)
    parser.add_argument("--lambda-bce", type=float)
    parser.add_argument("--lambda-dice", type=float)
    parser.add_argument("--lambda-consistency", type=float)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    scheduler_config: dict[str, object] = {}
    if args.profile:
        payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        profile = payload.get("profiles", {}).get(args.profile)
        if not isinstance(profile, dict):
            raise ValueError(f"missing training profile: {args.profile}")
        values = {
            "train_roots": profile.get("train_roots"),
            "val_roots": profile.get("val_roots"),
            "validation_protocol": profile.get("validation_protocol"),
            "latent_channels": profile.get("latent_channels"),
            "vae": profile.get("vae"),
            "output": profile.get("output"),
            "epochs": profile.get("epochs"),
            "batch_size": profile.get("batch_size"),
            "learning_rate": profile.get("learning_rate"),
            "residual_clip": profile.get("residual_clip"),
            "image_samples_per_batch": profile.get("image_samples_per_batch"),
            "lambda_latent": profile.get("loss", {}).get("latent"),
            "lambda_bce": profile.get("loss", {}).get("bce"),
            "lambda_dice": profile.get("loss", {}).get("dice"),
            "lambda_consistency": profile.get("loss", {}).get("consistency"),
        }
        for name, value in values.items():
            if getattr(args, name) is None and value is not None:
                setattr(args, name, Path(value) if name == "output" else value)
        if args.profile == "flux_crossfit":
            args.transfer_sd2 = True
        scheduler_config = dict(profile.get("lr_scheduler", {}))
    args.scheduler_config = scheduler_config
    defaults = {
        "latent_channels": 4,
        "residual_clip": 4.0,
        "image_samples_per_batch": 2,
        "lambda_latent": 1.0,
        "lambda_bce": 1.0,
        "lambda_dice": 1.0,
        "lambda_consistency": 0.0,
    }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    required = (
        "train_roots",
        "validation_protocol",
        "vae",
        "output",
        "epochs",
        "batch_size",
        "learning_rate",
    )
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        raise ValueError(f"missing training settings: {', '.join(missing)}")
    if args.profile == "sd21_stage1" and not args.checkpoint:
        parser.error("sd21_stage1 requires --checkpoint pointing to the original TAG-WM DVRD weights")
    if args.profile == "sd21_stage1" and not args.val_roots:
        parser.error("sd21_stage1 requires --val-roots with held-out validation samples")
    return args


def load_model(
    path: str | None,
    device: torch.device,
    latent_channels: int,
    transfer_sd2: bool,
) -> DVRDUNet:
    if transfer_sd2:
        if not path or latent_channels != 16:
            raise ValueError("--transfer-sd2 requires --checkpoint and --latent-channels 16")
        model, _report = transfer_sd2_to_flux(path, device)
        return model
    model = DVRDUNet(latent_channels)
    if path:
        payload = load_checkpoint(path)
        state = payload.get("model_state_dict", payload)
        first = state["encoder1.0.weight"]
        expected_input_channels = 2 * latent_channels
        if first.shape[1] == latent_channels and expected_input_channels != latent_channels:
            expanded = model.state_dict()
            for key, value in state.items():
                if key != "encoder1.0.weight":
                    expanded[key] = value
            expanded_first = torch.zeros_like(expanded["encoder1.0.weight"])
            expanded_first[:, :latent_channels].copy_(first)
            expanded["encoder1.0.weight"] = expanded_first
            state = expanded
        model.load_state_dict(state, strict=True)
    return model.to(device)


def _per_image_metrics(
    scores: np.ndarray, truths: np.ndarray, threshold: float
) -> dict[str, float]:
    prediction = scores >= float(threshold)
    dimensions = (1, 2, 3)
    tp = np.logical_and(prediction, truths).sum(dimensions)
    fp = np.logical_and(prediction, ~truths).sum(dimensions)
    fn = np.logical_and(~prediction, truths).sum(dimensions)
    tn = np.logical_and(~prediction, ~truths).sum(dimensions)
    return {
        "iou": float(np.mean(tp / np.maximum(tp + fp + fn, 1))),
        "f1": float(np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1))),
        "false_positive_rate": float(np.mean(fp / np.maximum(fp + tn, 1))),
    }


@torch.inference_mode()
def validate(model, loader, vae, device: torch.device, protocol: str) -> dict[str, float]:
    model.eval()
    latent_squared_error = 0.0
    latent_elements = 0
    bce_sum = dice_sum = 0.0
    logits_batches, mask_batches = [], []
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
    shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    for batch in loader:
        feature_key = "replay" if bool(batch["dual"][0]) else "feature"
        feature = batch[feature_key].to(device)
        target, mask = batch["target"].to(device), batch["mask"].to(device)
        output = model(feature)
        latent_squared_error += functional.mse_loss(output, target, reduction="sum").item()
        latent_elements += target.numel()
        logits = vae.decode((output / scaling + shift).to(vae.dtype)).sample.mean(
            1, keepdim=True
        ).float()
        if logits.shape[-2:] != mask.shape[-2:]:
            mask = functional.interpolate(mask, size=logits.shape[-2:], mode="nearest")
        bce_sum += (
            float(functional.binary_cross_entropy_with_logits(logits, mask))
            * output.shape[0]
        )
        probability = torch.sigmoid(logits)
        dimensions = (1, 2, 3)
        dice = 1 - (
            2 * (probability * mask).sum(dimensions) + 1
        ) / (probability.sum(dimensions) + mask.sum(dimensions) + 1)
        dice_sum += float(dice.sum())
        logits_batches.append(logits.cpu().numpy().astype(np.float32))
        mask_batches.append((mask >= 0.5).cpu().numpy())
    scores = np.concatenate(logits_batches)
    truths = np.concatenate(mask_batches).astype(bool)
    fixed = _per_image_metrics(scores, truths, 0.0)
    selected_tau = 0.0
    selected = fixed
    if protocol == "stage2":
        calibration_scores = scores[:, :, ::4, ::4]
        calibration_truths = truths[:, :, ::4, ::4]
        thresholds = np.unique(
            np.quantile(calibration_scores.reshape(-1), np.linspace(0.001, 0.999, 41))
        )
        selected_tau = max(
            (float(tau) for tau in thresholds),
            key=lambda tau: _per_image_metrics(
                calibration_scores, calibration_truths, tau
            )["iou"],
        )
        selected = _per_image_metrics(scores, truths, selected_tau)
    elif protocol == "flux":
        tampered = truths.reshape(truths.shape[0], -1).any(axis=1)
        prediction = scores[tampered] >= 0.0
        target = truths[tampered]
        tp = int(np.logical_and(prediction, target).sum())
        fp = int(np.logical_and(prediction, ~target).sum())
        fn = int(np.logical_and(~prediction, target).sum())
        selected = {
            **fixed,
            "iou": float(tp / max(tp + fp + fn, 1)),
        }
    sample_count = int(scores.shape[0])
    return {
        "latent_mse": latent_squared_error / max(latent_elements, 1),
        "image_bce": bce_sum / sample_count,
        "image_dice_loss": dice_sum / sample_count,
        "iou_at_zero": fixed["iou"],
        "f1_at_zero": fixed["f1"],
        "false_positive_rate_at_zero": fixed["false_positive_rate"],
        "selected_tau": selected_tau,
        "selection_iou": selected["iou"],
        "samples": sample_count,
    }


def main() -> None:
    args = arguments()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if args.validation_protocol == "flux" and args.latent_channels != 16:
        raise ValueError("the FLUX protocol requires --latent-channels 16")
    if args.validation_protocol != "flux" and args.latent_channels != 4:
        raise ValueError("SD2 stage-1/stage-2 require --latent-channels 4")
    dataset = LocatorDataset(discover_samples(args.train_roots), args.residual_clip)
    first_is_dual = bool(dataset[0]["dual"])
    if args.validation_protocol == "stage1" and first_is_dual:
        raise ValueError("stage-1 expects single-reference samples")
    if args.validation_protocol in {"stage2", "flux"} and not first_is_dual:
        raise ValueError(f"{args.validation_protocol} expects dual-reference samples")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = None
    if args.val_roots:
        val_loader = DataLoader(
            LocatorDataset(discover_samples(args.val_roots), args.residual_clip),
            batch_size=max(1, args.batch_size // 2),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    model = load_model(args.checkpoint, device, args.latent_channels, args.transfer_sd2)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = None
    if val_loader is not None:
        scheduler_settings = args.scheduler_config
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(
                scheduler_settings.get(
                    "mode", "min" if args.validation_protocol == "stage1" else "max"
                )
            ),
            factor=float(scheduler_settings.get("factor", 0.5)),
            patience=int(
                scheduler_settings.get(
                    "patience", 1 if args.validation_protocol == "flux" else 2
                )
            ),
            threshold=float(
                scheduler_settings.get(
                    "threshold", 1e-3 if args.validation_protocol == "stage1" else 1e-4
                )
            ),
            min_lr=float(
                scheduler_settings.get(
                    "min_lr", 1e-5 if args.validation_protocol == "stage1" else 1e-6
                )
            ),
        )
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(
        args.vae,
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    ).to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    history = []
    best_selection = -float("inf")
    if val_loader is not None and args.validation_protocol == "stage2":
        initial = validate(model, val_loader, vae, device, args.validation_protocol)
        best_selection = float(initial["selection_iou"])
        initial_state = {
            "epoch": 0,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "history": history,
            "initial_validation": initial,
        }
        torch.save(initial_state, args.output / "best_iou.pt")
        (args.output / "initial_validation.json").write_text(
            json.dumps(initial, indent=2) + "\n"
        )
        print(json.dumps({"epoch": 0, "validation": initial}), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "latent": 0.0, "bce": 0.0, "dice": 0.0, "cons": 0.0}
        seen = 0
        for batch in loader:
            target, mask = batch["target"].to(device), batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            if bool(batch["dual"][0]):
                oracle, replay = batch["oracle"].to(device), batch["replay"].to(device)
                oracle_output, replay_output = model(oracle), model(replay)
                count = min(args.image_samples_per_batch, oracle.shape[0])
                indices = torch.randperm(oracle.shape[0], device=device)[:count]
                oracle_loss = decoded_supervision(
                    oracle_output[indices], target[indices], mask[indices], vae
                )
                replay_loss = decoded_supervision(
                    replay_output[indices], target[indices], mask[indices], vae
                )
                latent = 0.5 * (
                    functional.mse_loss(oracle_output, target)
                    + functional.mse_loss(replay_output, target)
                )
                bce = 0.5 * (oracle_loss["bce"] + replay_loss["bce"])
                dice = 0.5 * (oracle_loss["dice"] + replay_loss["dice"])
                consistency = functional.l1_loss(
                    torch.sigmoid(replay_loss["logits"]),
                    torch.sigmoid(oracle_loss["logits"]).detach(),
                )
            else:
                feature = batch["feature"].to(device)
                output = model(feature)
                count = min(args.image_samples_per_batch, feature.shape[0])
                indices = torch.randperm(feature.shape[0], device=device)[:count]
                losses = decoded_supervision(
                    output[indices], target[indices], mask[indices], vae
                )
                latent = functional.mse_loss(output, target)
                bce, dice = losses["bce"], losses["dice"]
                consistency = torch.zeros((), device=device)
            loss = (
                args.lambda_latent * latent
                + args.lambda_bce * bce
                + args.lambda_dice * dice
                + args.lambda_consistency * consistency
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            optimizer.step()
            batch_size = int(target.shape[0])
            seen += batch_size
            for key, value in {
                "loss": loss,
                "latent": latent,
                "bce": bce,
                "dice": dice,
                "cons": consistency,
            }.items():
                totals[key] += float(value.detach()) * batch_size
        row = {"epoch": epoch, **{key: value / seen for key, value in totals.items()}}
        if val_loader is not None:
            validation = validate(
                model, val_loader, vae, device, args.validation_protocol
            )
            row["validation"] = validation
            if args.validation_protocol == "stage1":
                scheduler_value = (
                    args.lambda_latent * validation["latent_mse"]
                    + args.lambda_bce * validation["image_bce"]
                    + args.lambda_dice * validation["image_dice_loss"]
                )
                row["validation_objective"] = scheduler_value
            else:
                scheduler_value = validation["selection_iou"]
            scheduler.step(scheduler_value)
            row["learning_rate"] = float(optimizer.param_groups[0]["lr"])
        history.append(row)
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "config": config,
            "history": history,
        }
        torch.save(state, args.output / "last.pt")
        selection = (
            float(row["validation"]["selection_iou"])
            if "validation" in row
            else -float(row["loss"])
        )
        if selection > best_selection:
            best_selection = selection
            torch.save(state, args.output / "best_iou.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    (args.output / "status.json").write_text(
        json.dumps({"state": "complete", "best_selection_iou": best_selection}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
