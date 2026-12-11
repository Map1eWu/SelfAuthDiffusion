import numpy as np
import torch

from selfauth.localization import train_free_score
from selfauth.metrics import localization_metrics


def test_train_free_score_is_amplitude_weighted():
    reference = torch.tensor([[[[1.0]], [[3.0]]]])
    observed = torch.tensor([[[[-1.0]], [[3.0]]]])
    score = train_free_score(observed, reference, smooth_sigma=0.0)
    assert np.allclose(score, [[0.25]])


def test_perfect_localization_metrics():
    target = np.zeros((16, 16), dtype=bool)
    target[4:12, 4:12] = True
    result = localization_metrics(target, target, target.astype(np.float32))
    assert result["iou"] == 1.0
    assert result["pixel_f1"] == 1.0
    assert result["boundary_f1"] == 1.0
