import numpy as np

from selfauth.metrics import detection_summary, operating_point_at_fpr
from selfauth.verification import NEGATIVE_CATEGORIES, pooled_indices, summarize_verification


def test_operating_point_uses_only_passed_unwatermarked_scores():
    positive = np.array([0.8, 0.9, 1.0])
    unwatermarked = np.linspace(-0.2, 0.2, 1000)
    point = operating_point_at_fpr(positive, unwatermarked, 0.001)
    assert point.observed_fpr <= 0.001
    assert point.tpr == 1.0
    summary = detection_summary(positive, unwatermarked)
    assert summary["negative_protocol"] == "unwatermarked_only"


def test_pooled_quota_tied_threshold_and_separate_category_auc():
    ids = range(7000, 7500)
    selected = pooled_indices(ids)
    assert all(len(group) == 375 for group in selected.values())
    assert all(sum(i in group for group in selected.values()) == 3 for i in ids)
    rows = {i: dict(positive=0.5, **dict.fromkeys(NEGATIVE_CATEGORIES, 0.0)) for i in ids}
    # Two tied false positives exceed the one-FP allowance. An excluded third
    # negative still counts in the separate, full-category AUC.
    a, b = sorted(selected["wrong_key"])[:2]
    c = min(set(ids) - selected["wrong_key"])
    for i in (a, b, c):
        rows[i]["wrong_key"] = 0.5
    result = summarize_verification({"clean": rows})["by_condition"]["clean"]
    assert result["num_negative"] == 1500 and result["num_positive"] == 500
    assert result["tpr_percent"] == 0 and result["observed_fpr"] == 0
    assert np.isclose(result["roc_auc"], 1 - 1/1500)
    assert np.isclose(result["per_category_auc"]["wrong_key"], 1 - 1.5/500)
