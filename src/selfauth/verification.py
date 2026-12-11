"""Proposed image-level detection protocol for pooled and per-category negatives."""

from hashlib import sha256
from statistics import mean

import numpy as np

from selfauth.metrics import binary_roc_auc, operating_point_at_fpr


NEGATIVE_CATEGORIES = ("no_watermark", "wrong_key", "wrong_message", "other_user")


def pooled_indices(indices):
    """The same score-independent split is shared across all attack conditions."""
    ordered = sorted(indices, key=lambda i: sha256(f"table1-mixed-20261204/{i}".encode()).digest())
    n = len(ordered)
    if n < 2 or len(set(ordered)) != n:
        raise ValueError("multi-negative evaluation needs at least two distinct prompt indices")
    # At N=500, each category omits its own contiguous block of 125 sorted IDs.
    # For smaller runs retain floor(3*N/4) per category, wrapping the last block.
    keep = 3 * n // 4
    all_ids = set(ordered)
    selected = {}
    for j, category in enumerate(NEGATIVE_CATEGORIES):
        start = j * n // 4
        omitted = {ordered[(start + offset) % n] for offset in range(n - keep)}
        selected[category] = all_ids - omitted
    return selected


def _auc(positives, negatives):
    scores = np.concatenate((positives, negatives))
    labels = np.arange(len(scores)) < len(positives)
    return float(binary_roc_auc(labels, scores))


def summarize_verification(by_condition):
    """Input: condition -> prompt index -> positive and four negative scores."""
    if "clean" not in by_condition:
        raise ValueError("missing clean condition")
    indices = sorted(by_condition["clean"])
    selected = pooled_indices(indices)
    cells = {}
    for name, rows in by_condition.items():
        if rows.keys() != set(indices):
            raise ValueError(f"inconsistent prompt indices in {name}")
        positives = [rows[i]["positive"] for i in indices]
        if not np.isfinite(positives).all():
            raise ValueError(f"nonfinite positive score in {name}")
        pooled = []
        per_category = {}
        for category in NEGATIVE_CATEGORIES:
            negatives = [rows[i][category] for i in indices]
            if not np.isfinite(negatives).all():
                raise ValueError(f"nonfinite {category} score in {name}")
            per_category[category] = _auc(positives, negatives)
            pooled.extend(rows[i][category] for i in sorted(selected[category]))
        point = operating_point_at_fpr(positives, pooled, 0.001)
        cells[name] = dict(num_positive=len(indices), num_negative=len(pooled),
                           roc_auc=_auc(positives, pooled), tpr_percent=100 * point.tpr,
                           threshold=point.threshold, observed_fpr=point.observed_fpr,
                           per_category_auc=per_category)
    summary = dict(by_condition=cells)
    attacked = [cell for name, cell in cells.items() if name != "clean"]
    if attacked:
        summary["attack_avg"] = {k: mean(cell[k] for cell in attacked)
                                 for k in ("roc_auc", "tpr_percent")}
        summary["attack_avg"]["per_category_auc"] = {
            k: mean(cell["per_category_auc"][k] for cell in attacked) for k in NEGATIVE_CATEGORIES
        }
    return summary
