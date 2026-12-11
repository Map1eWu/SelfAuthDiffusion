"""Exercise the paper-facing entry points without external diffusion weights."""

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from selfauth.config import load_config
from selfauth.pipeline import SelfAuthenticatingPipeline


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


class Adapter:
    latent_channels = 4

    def __init__(self):
        self.generations = self.inversions = self.regenerations = 0

    def generate(self, prompt, initial_latent, **kwargs):
        self.generations += 1
        self.latent = initial_latent
        return Image.new("RGB", (512, 512), (37, 51, 79))

    def invert(self, image, **kwargs):
        self.inversions += 1
        return self.latent

    def regenerate(self, image):
        self.regenerations += 1
        return image


class HalfImageLocator:
    def score(self, inverted, reference, residual_clip):
        logits = np.full((512, 512), -40, dtype=np.float32)
        logits[:256] = 40
        return logits


@pytest.fixture
def pipeline(monkeypatch):
    config = load_config(ROOT / "configs/sd21.yaml")
    pipe = SelfAuthenticatingPipeline(Adapter(), np.ones((4, 64, 64), dtype=np.float32))
    monkeypatch.setattr(evaluate, "build_pipeline", lambda *_: (config, pipe))
    return pipe


def run(*options):
    args = evaluate.build_parser().parse_args([*map(str, options), "--config", "unused", "--device", "cpu"])
    args.function(args)


def test_rectified_payload_uses_clean_carriers_without_target(pipeline):
    record = pipeline.generate("test", latent_seed=5, payload_seed=42)
    pairing = pipeline.codec.pairing(5, pipeline.latent_shape)
    a, b = pairing.positive_indices[0], pairing.negative_indices[0]
    top_half = ((a % 4096) < 2048) & ((b % 4096) < 2048)
    damaged = pipeline.adapter.latent.flatten()
    damaged[a[top_half]] *= -1000
    damaged[b[top_half]] *= -1000
    result = pipeline.authenticate(record.image, latent_seed=5, locator=HalfImageLocator())
    assert pipeline.adapter.inversions == 1
    assert result.provisional.bits[0] != record.payload[0]
    assert result.decoded.bits == record.payload
    assert result.mask[:256].all() and not result.mask[256:].any()


@pytest.mark.parametrize("attacked,conditions", [(False, 1), (True, 10)])
def test_recovery_switch(tmp_path, pipeline, attacked, conditions):
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["test"]')
    run("recovery", "--prompts", prompts, "--num", 1, "--output", tmp_path,
        *(["--attacks"] if attacked else []))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary["bitacc"]) == conditions and summary["bitacc"]["clean"] == 1
    assert ("attack_avg_bitacc" in summary) == attacked
    assert "verification" not in summary
    assert "verification_scores" not in json.loads((tmp_path / "recovery.jsonl").read_text().splitlines()[0])
    assert pipeline.adapter.generations == 1 and pipeline.adapter.inversions == conditions
    assert pipeline.adapter.regenerations == int(attacked)


@pytest.mark.parametrize("attacked", [False, True])
def test_multi_negative_trials(tmp_path, pipeline, monkeypatch, attacked):
    # Encode a stable image ID so a model-free inversion recovers its own latent.
    latents = {}
    calls = []
    def generate(prompt, initial_latent, **kwargs):
        image_id = len(latents) + 1
        latents[image_id] = initial_latent
        return Image.new("RGB", (8, 8), (image_id, 0, 0))

    def invert(image, **kwargs):
        return latents[image.getpixel((0, 0))[0]]

    def attack(image, name, strength, seed, adapter):
        calls.append((image.getpixel((0, 0))[0], name, seed))
        return image

    monkeypatch.setattr(pipeline.adapter, "generate", generate)
    monkeypatch.setattr(pipeline.adapter, "invert", invert)
    monkeypatch.setattr(evaluate, "recovery_attack", attack)
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["unused", "one", "two", "three", "four"]')
    run("recovery", "--prompts", prompts, "--start", 1, "--num", 4, "--output", tmp_path,
        "--multi-negative", *(["--attacks"] if attacked else []))
    rows = [json.loads(line) for line in (tmp_path / "recovery.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "summary.json").read_text())
    verification = summary["verification"]
    assert len(latents) == 8
    assert len(rows) == 4 * (10 if attacked else 1)
    assert [r["other_prompt_index"] for r in rows if r["condition"] == "clean"] == [2, 3, 4, 1]
    assert ("attack_avg" in verification) == attacked
    ids = {r["prompt_index"]: calls[3*j][0] for j, r in enumerate(rows)}
    for j, row in enumerate(rows):
        i, other = row["prompt_index"], row["other_prompt_index"]
        trial = calls[3*j:3*j+3]
        assert all((name, seed) == (row["condition"], row["attack_seed"]) for _, name, seed in trial)
        assert trial[2][0] == ids[other] and trial[1][0] not in ids.values()
        payload = evaluate.sample_message_bits(256, 42+i)
        wrong_payload = evaluate.sample_message_bits(256, 42+i+2000003)
        scored = row["verification_scores"]
        for category, img, key, claim in [
            ("positive", ids[i], 5+i, payload), ("wrong_message", ids[i], 5+i, wrong_payload),
            ("wrong_key", ids[i], 5+i+1000003, payload), ("other_user", ids[other], 5+i, payload),
            ("no_watermark", trial[1][0], 5+i, payload),
        ]:
            evidence = pipeline.codec.decode(latents[img], key, sigma_map=pipeline.sigma_map).normalized_scores
            assert scored[category] == pytest.approx((evidence * (2 * claim - 1)).mean().item())
    clean = verification["by_condition"]["clean"]
    assert (clean["num_positive"], clean["num_negative"]) == (4, 12)
    assert clean["tpr_percent"] == 100 and clean["roc_auc"] == 1


def test_degraded_localization(tmp_path, pipeline):
    source = pipeline.generate("", latent_seed=7005, payload_seed=7042)
    source.image.save(tmp_path / "edit.png")
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[:128] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    row = dict(image="edit.png", mask="mask.png", prompt_index=7000, latent_seed=7005,
               editor="splicing", ratio=0.3)
    manifest, output = tmp_path / "input.jsonl", tmp_path / "result.jsonl"
    manifest.write_text(json.dumps(row))
    run("localization", "--manifest", manifest, "--degraded", "--output", output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {r["attack"]: r["strength"] for r in rows} == {
        "clean": None, "brightness_jitter": 2, "gaussian_blur": 3, "gaussian_noise": .07, "jpeg": 30}
    assert rows[1]["seed"] == 2058787322
    assert set(rows[0]["metrics"]) == {"bitacc", "iou", "pixel_f1", "pixel_auroc"}
    assert rows[0]["metrics"]["bitacc"] == 1
    assert pipeline.adapter.inversions == 5
    assert len(json.loads(output.with_suffix(".summary.json").read_text())["by_condition"]) == 5


def test_speed_shares_only_generation_and_inversion(tmp_path, pipeline, monkeypatch):
    monkeypatch.setattr(evaluate, "load_locator", lambda *_: HalfImageLocator())
    output = tmp_path / "speed.json"
    run("speed", "--branch", "both", "--checkpoint", "test", "--num", 2, "--output", output)
    result = json.loads(output.read_text())
    assert set(result["mean"]) == {"tf", "ta"} and len(result["rows"]) == 4
    assert pipeline.adapter.inversions == pipeline.adapter.generations == 2
    for row in result["rows"]:
        assert row["verify"] == pytest.approx(row["inversion"] + row["decode_loc"])
        assert row["e2e"] == pytest.approx(row["generation"] + row["verify"])


def test_actual_ddim_scheduler_and_timestep_order(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    from types import SimpleNamespace
    from selfauth.diffusion.sd21 import SD21Adapter

    calls = []
    class Model:
        _execution_device = torch.device("cpu")
        scheduler = diffusers.DPMSolverMultistepScheduler(num_train_timesteps=1000)
        def to(self, device):
            return self

        def unet(self, inputs, timestep, **kwargs):
            calls.append(int(timestep))
            return SimpleNamespace(sample=torch.zeros_like(inputs))

    monkeypatch.setattr(diffusers.StableDiffusionPipeline, "from_pretrained", lambda *a, **kw: Model())
    adapter = SD21Adapter.from_pretrained("test", device="cpu", dtype=torch.float32)
    scheduler = adapter.pipeline.scheduler
    assert isinstance(scheduler, diffusers.DDIMScheduler)
    monkeypatch.setattr(adapter, "_text_embedding", lambda prompt: torch.zeros(1, 2, 3))
    z = torch.ones(1, 4, 8, 8)
    monkeypatch.setattr(adapter, "image_to_latent", lambda image: z)
    inverted = adapter.invert(None)
    assert len(calls) == 50 and calls == scheduler.timesteps.flip(0).tolist()
    calls.clear()
    restored = adapter._ddim_pass(inverted, 50, "", 7.5, invert=False)
    assert calls == scheduler.timesteps.tolist()
    torch.testing.assert_close(restored, z, atol=1e-4, rtol=1e-4)
