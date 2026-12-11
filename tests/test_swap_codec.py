import numpy as np
import torch

from selfauth.watermark import SwapCodec, sample_message_bits


def test_embedding_preserves_exact_multiset_and_decodes_cleanly():
    codec = SwapCodec(message_length=256)
    template = torch.empty(1, 4, 64, 64)
    bits = sample_message_bits(256, 42).tolist()
    embedded = codec.embed(template, bits, seed=5)
    original = codec.pairing(5, (4, 64, 64)).original
    assert torch.equal(torch.sort(embedded.flatten()).values, torch.sort(original.flatten()).values)
    decoded = codec.decode(embedded, 5, mode="sum")
    assert decoded.bits == bits


def test_llr_decodes_cleanly_with_constant_sigma():
    codec = SwapCodec(message_length=256)
    bits = sample_message_bits(256, 7).tolist()
    embedded = codec.embed(torch.empty(1, 4, 64, 64), bits, seed=19)
    sigma = np.full((4, 64, 64), 0.5, dtype=np.float32)
    assert codec.decode(embedded, 19, mode="llr", sigma_map=sigma).bits == bits


def test_seed_and_payload_are_deterministic():
    assert torch.equal(sample_message_bits(256, 42), sample_message_bits(256, 42))
    codec = SwapCodec()
    first = codec.pairing(5, (4, 64, 64)).original
    second = SwapCodec().pairing(5, (4, 64, 64)).original
    assert torch.equal(first, second)
