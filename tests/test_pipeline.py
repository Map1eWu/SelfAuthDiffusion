import numpy as np
import torch
from PIL import Image

from selfauth.pipeline import SelfAuthenticatingPipeline


class DummyAdapter:
    latent_channels = 4

    def __init__(self):
        self.latent = None

    def generate(self, prompt, initial_latent, **kwargs):
        self.latent = initial_latent.clone()
        return Image.new("RGB", (512, 512))

    def invert(self, image, **kwargs):
        return self.latent.clone()


def test_end_to_end_clean_authentication_and_localization():
    adapter = DummyAdapter()
    pipeline = SelfAuthenticatingPipeline(adapter, np.ones((4, 64, 64), np.float32))
    generated = pipeline.generate("test", latent_seed=5, payload_seed=42)
    result = pipeline.authenticate(
        generated.image,
        latent_seed=5,
        expected_payload=generated.payload,
    )
    assert result.bit_accuracy == 1.0
    assert np.isclose(result.detection_score, 1.0)
    score, mask = pipeline.localize_train_free(
        result.inverted_latent,
        latent_seed=5,
        provisional_bits=result.decoded.bits,
    )
    assert np.allclose(score, 0.0)
    assert not mask.any()

