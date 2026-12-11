"""NumPy-only detection ROC and image-localization metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

BOUNDARY_TOLERANCE_DIAGONAL_FRACTION = 0.0075


def binary_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    truth = np.asarray(labels, dtype=bool).reshape(-1)
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    positives, negatives = int(truth.sum()), int((~truth).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC requires both classes")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
        start = stop
    positive_rank_sum = float(ranks[truth].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def binary_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth = np.asarray(labels, dtype=bool).reshape(-1)
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    positives, negatives = int(truth.sum()), int((~truth).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC curve requires both classes")
    order = np.argsort(values, kind="mergesort")[::-1]
    truth, values = truth[order], values[order]
    distinct = np.where(np.diff(values))[0]
    indices = np.r_[distinct, truth.size - 1]
    true_positive = np.cumsum(truth)[indices]
    false_positive = 1 + indices - true_positive
    initial_threshold = np.nextafter(values[0], np.inf)
    return (
        np.r_[0.0, false_positive / negatives],
        np.r_[0.0, true_positive / positives],
        np.r_[initial_threshold, values[indices]],
    )


@dataclass(frozen=True)
class OperatingPoint:
    target_fpr: float
    threshold: float
    observed_fpr: float
    tpr: float


def operating_point_at_fpr(
    positive_scores: np.ndarray,
    unwatermarked_scores: np.ndarray,
    target_fpr: float = 0.001,
) -> OperatingPoint:
    positives = np.asarray(positive_scores, dtype=np.float64).reshape(-1)
    negatives = np.asarray(unwatermarked_scores, dtype=np.float64).reshape(-1)
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("positive and unwatermarked score arrays must be non-empty")
    if not (0.0 < target_fpr < 1.0):
        raise ValueError("target_fpr must be in (0, 1)")
    if not np.isfinite(positives).all() or not np.isfinite(negatives).all():
        raise ValueError("scores must be finite")
    allowed = int(np.floor(target_fpr * negatives.size))
    descending = np.sort(negatives)[::-1]
    if allowed == 0:
        threshold = float(np.nextafter(descending[0], np.inf))
    elif allowed >= negatives.size:
        threshold = float(np.nextafter(descending[-1], -np.inf))
    else:
        threshold = float(np.nextafter(descending[allowed], np.inf))
    observed_fpr = float(np.mean(negatives >= threshold))
    tpr = float(np.mean(positives >= threshold))
    return OperatingPoint(float(target_fpr), threshold, observed_fpr, tpr)


def detection_summary(
    positive_scores: np.ndarray,
    unwatermarked_scores: np.ndarray,
    target_fprs: tuple[float, ...] = (0.01, 0.001),
) -> dict[str, object]:
    positives = np.asarray(positive_scores, dtype=np.float64).reshape(-1)
    negatives = np.asarray(unwatermarked_scores, dtype=np.float64).reshape(-1)
    labels = np.concatenate((np.ones(positives.size), np.zeros(negatives.size)))
    scores = np.concatenate((positives, negatives))
    summary: dict[str, object] = {
        "negative_protocol": "unwatermarked_only",
        "num_positive": int(positives.size),
        "num_negative": int(negatives.size),
        "roc_auc": float(binary_roc_auc(labels, scores)),
        "operating_points": {},
    }
    for target in target_fprs:
        point = operating_point_at_fpr(positives, negatives, target)
        summary["operating_points"][f"tpr_at_{target:g}_fpr"] = point.__dict__
    fpr, tpr, thresholds = binary_roc_curve(labels, scores)
    summary["roc_curve"] = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
    }
    return summary


def _boundary(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    eroded = binary_erosion(binary, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return np.logical_xor(binary, eroded)


def boundary_f1(
    prediction: np.ndarray,
    target: np.ndarray,
    tolerance_fraction: float = BOUNDARY_TOLERANCE_DIAGONAL_FRACTION,
) -> dict[str, float]:
    predicted_boundary, target_boundary = _boundary(prediction), _boundary(target)
    height, width = predicted_boundary.shape
    tolerance = float(tolerance_fraction * math.hypot(height, width))
    predicted_count, target_count = int(predicted_boundary.sum()), int(target_boundary.sum())
    if predicted_count:
        precision = float(
            (distance_transform_edt(~target_boundary)[predicted_boundary] <= tolerance).mean()
        )
    else:
        precision = 1.0 if target_count == 0 else 0.0
    if target_count:
        recall = float(
            (distance_transform_edt(~predicted_boundary)[target_boundary] <= tolerance).mean()
        )
    else:
        recall = 1.0 if predicted_count == 0 else 0.0
    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": 2.0 * precision * recall / max(precision + recall, 1e-12),
        "boundary_tolerance_fraction": float(tolerance_fraction),
        "boundary_tolerance_pixels": tolerance,
    }


def localization_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    score: np.ndarray,
    tolerance_fraction: float = BOUNDARY_TOLERANCE_DIAGONAL_FRACTION,
) -> dict[str, float | int]:
    predicted, ground_truth = np.asarray(prediction, bool), np.asarray(target, bool)
    continuous = np.asarray(score, np.float64)
    if predicted.shape != ground_truth.shape or continuous.shape != ground_truth.shape:
        raise ValueError("prediction, target, and score must have identical shapes")
    if not np.isfinite(continuous).all():
        raise ValueError("score contains non-finite values")
    tp = int(np.logical_and(predicted, ground_truth).sum())
    fp = int(np.logical_and(predicted, ~ground_truth).sum())
    fn = int(np.logical_and(~predicted, ground_truth).sum())
    tn = int(np.logical_and(~predicted, ~ground_truth).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    result: dict[str, float | int] = {
        "iou": tp / max(tp + fp + fn, 1),
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_f1": 2.0 * precision * recall / max(precision + recall, 1e-12),
        "false_positive_rate": fp / max(fp + tn, 1),
        "predicted_positive_area": float(predicted.mean()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    result["pixel_auroc"] = (
        float(binary_roc_auc(ground_truth.ravel(), continuous.ravel()))
        if ground_truth.any() and (~ground_truth).any()
        else float("nan")
    )
    result.update(boundary_f1(predicted, ground_truth, tolerance_fraction))
    return result


def clean_false_alarm_metrics(prediction: np.ndarray, score: np.ndarray) -> dict[str, float]:
    predicted, continuous = np.asarray(prediction, bool), np.asarray(score, np.float64)
    if predicted.shape != continuous.shape or not np.isfinite(continuous).all():
        raise ValueError("invalid clean prediction or score")
    return {
        "clean_false_alarm_area": float(predicted.mean()),
        "score_mean": float(continuous.mean()),
        "score_max": float(continuous.max()),
        "score_p95": float(np.percentile(continuous, 95)),
    }
