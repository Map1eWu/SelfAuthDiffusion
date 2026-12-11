import torch

from selfauth.locator import load_checkpoint


def test_checkpoint_round_trip(tmp_path):
    original = tmp_path / "original.pt"
    torch.save({"model_state_dict": {"weight": torch.arange(12)}}, original)
    loaded = load_checkpoint(original)
    assert torch.equal(loaded["model_state_dict"]["weight"], torch.arange(12))
