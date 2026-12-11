import numpy as np
import torch

from selfauth.training import (
    LocatorDataset,
    save_dual_reference_sample,
    save_single_reference_sample,
)


def test_single_and_dual_samples_round_trip(tmp_path):
    inverted = torch.ones(1, 4, 64, 64)
    reference = inverted.clone()
    reference[:, :, :8, :8] *= -1
    target = torch.zeros(1, 4, 64, 64)
    single = tmp_path / "single.npz"
    save_single_reference_sample(
        single,
        inverted=inverted,
        reference=reference,
        target_latent=target,
        mask512=np.zeros((512, 512), dtype=np.uint8),
    )
    first = LocatorDataset([single])[0]
    assert first["feature"].shape == (8, 64, 64)
    assert first["mask"].shape == (1, 512, 512)

    dual = tmp_path / "dual.npz"
    save_dual_reference_sample(
        dual,
        oracle_inverted=inverted,
        replay_inverted=inverted,
        oracle_reference=reference,
        replay_reference=reference,
        target_latent=target,
        mask512=np.zeros((512, 512), dtype=np.uint8),
    )
    second = LocatorDataset([dual])[0]
    assert second["oracle"].shape == (8, 64, 64)
    assert second["replay"].shape == (8, 64, 64)
    assert second["mask"].shape == (1, 512, 512)
