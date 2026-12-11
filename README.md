# Self-Authenticating Diffusion Watermarking for Provenance Verification and Tamper Localization

**English** · [简体中文](README.zh-CN.md)

We propose SelfAuthDiffusion, a self-authenticating diffusion watermarking method that uses the same pairs of latent coefficients to embed a watermark and localize tampering. Each bit is encoded by keeping or swapping paired values in the initial noise, preserving every sampled value. At verification, the image-specific key κ and the provisionally decoded payload reconstruct a latent reference. Sign mismatches between this reference and the inverted image latent reveal likely edits. Rectified decoding then uses the resulting tamper map to downweight unreliable pairs when recovering the final payload.

## Method

![SelfAuthDiffusion pipeline showing watermark embedding, image attacks, weighted pair difference decoding, tamper localization, and rectified decoding.](docs/pipeline.png)

1. **Watermark embedding.** The key determines pairs of positive and negative values in the initial Gaussian noise. Keeping or swapping each pair embeds the payload while preserving the exact set of latent values and their multiplicities.
2. **Weighted pair difference decoding.** DDIM inversion maps the suspect image back to latent space. The decoder combines the evidence from each bit's pairs, weighting it by pair separation and inversion reliability, to obtain a provisional payload.
3. **Tamper localization and rectified decoding.** The key and provisional payload reconstruct a reference latent. Differences between the inverted and reference latents yield a tamper map, using either training-free localization (TF) or trainable refinement (TA). Rectified decoding uses this map to downweight unreliable pairs and recover the final payload from the same inversion.

## Getting started

Run the commands from the repository root with Python 3.10+ and a CUDA GPU. The SD2.1 configuration expects Stable Diffusion 2.1-base weights; for a local copy, set `model.pretrained` in [configs/sd21.yaml](configs/sd21.yaml). The SD2.1 inversion-error map used for decoding is included.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[diffusion]"
```

### Generate and recover a watermark

Generate an image, then recover its payload using the same image-specific latent seed. The generation example uses a CPU generator seeded with 42 to create the message.

```bash
selfauth generate --config configs/sd21.yaml \
  --prompt "a photograph of a lighthouse at sunset" \
  --latent-seed 5 --payload-seed 42 --output outputs/lighthouse.png

selfauth authenticate --config configs/sd21.yaml \
  --image outputs/lighthouse.png --latent-seed 5
```

The second command prints the provisional and final decoded bits. Add `--payload-seed 42` to compare the result with the embedded message and report BitAcc.

### Localize an edit

Edit a region of the generated image and save it as `outputs/lighthouse_edited.png`, preserving its dimensions and alignment. Use the original image's key to estimate the tamper mask.

```bash
selfauth localize --config configs/sd21.yaml \
  --image outputs/lighthouse_edited.png --latent-seed 5 \
  --output outputs/lighthouse_mask.png
```

This writes a binary mask and a continuous score map (`outputs/lighthouse_mask.score.npy`). TF works with the bundled calibration map. To run TA, pass the final SD2.1 locator weights with `--checkpoint` to either `localize` or `authenticate`. The public TA checkpoint is pending release. [Weight and calibration details](assets/README.md)

## Evaluation

For **Table 1 verification**, supply the ordered COCO prompt JSON. The example selects prompt indices 7000–7499 and reports Clean and nine independent attacks. Each condition uses 500 positives and 1,500 pooled negatives, with 375 each from unwatermarked images, wrong keys, wrong messages, and other users.

```bash
python scripts/evaluate.py recovery --config configs/sd21.yaml \
  --prompts prompts.json --start 7000 --num 500 --attacks --multi-negative \
  --output outputs/table1
```

See `summary.json` for BitAcc, pooled ROC-AUC, TPR at FPR ≤ 0.1%, and per-category AUC. For Clean BitAcc alone, omit both evaluation flags. The public generator samples payloads on CPU; newly generated scores can differ from the archived paper results.

| Task | How to run it |
|---|---|
| Edited-image localization | Run `python scripts/evaluate.py localization` with an edited-image manifest. Add `--degraded` for the four Table 2 distortions and `--checkpoint` for TA. |
| Inference time | Run `python scripts/evaluate.py speed` with `--branch tf`, `ta`, or `both`. TA requires a checkpoint. |
| Train the locator | Initialize stage 1 from the TAG-WM authors' DVRD checkpoint, then initialize stage 2 from the best stage-1 weights. |

The [reproduction guide](docs/REPRODUCE.md) gives manifest formats, attack strengths, metric aggregation, training commands, and experimental FLUX.1-schnell calibration instructions. The [research environment](requirements/research.txt) records the package versions.

## Code guide

| File | Start here for |
|---|---|
| [pipeline.py](src/selfauth/pipeline.py) | End-to-end generation, reference reconstruction, localization and rectified decoding |
| [watermark.py](src/selfauth/watermark.py) | Keyed pairing, swap embedding, weighted decoding and verification scores |
| [sd21.py](src/selfauth/diffusion/sd21.py) | SD2.1 generation and DDIM inversion |
| [localization.py](src/selfauth/localization.py) and [locator.py](src/selfauth/locator.py) | TF scoring and TA inference |
| [evaluate.py](scripts/evaluate.py) and [verification.py](src/selfauth/verification.py) | Evaluation entry points and Table 1 negative sampling |

To run the tests, install `pip install -e ".[diffusion,dev]"` and run `pytest`.

## Citation

```bibtex
@inproceedings{kong2027selfauth,
  title     = {Self-Authenticating Diffusion Watermarking for Provenance Verification and Tamper Localization},
  author    = {Kong, Xiaoxi and Wu, Jiajie and Chang, Qi and Li, Bin},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). Third-party model weights retain their respective licenses.
