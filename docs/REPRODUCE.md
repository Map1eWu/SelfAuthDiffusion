# Reproduction reference

## Payload recovery

`recovery` reports final BitAcc as a fraction for each prompt and condition.
The default is Clean. For SD2.1, `--attacks` evaluates brightness jitter (6),
21 rounds of channel transcoding, Gaussian blur (radius 4), Gaussian noise
(0.3), JPEG (quality 10), pixel dropout (0.3), random resized crop (scale and
aspect ratio 0.6), resize (0.2), and one SD2.1 empty-prompt DDIM regeneration
(50 inversion steps and 50 generation steps). Each attack starts from the same
watermarked image. Attack Avg. is the unweighted mean of the nine condition means.
Prompt indices are absolute. The public payload generator samples on CPU; for
replaying externally generated images, use the original embedded bits as ground truth.

### Multi-negative verification

```bash
python scripts/evaluate.py recovery --config configs/sd21.yaml --prompts prompts.json --start 7000 --num 500 --attacks --multi-negative --output outputs/table1
```

For each registered claim and attack, the evaluator saves five verification
scores in `recovery.jsonl`. The positive score aligns the provisional normalized
bit evidence with the claimed payload. Wrong-key and wrong-message trials
reuse the same inverted watermarked image, changing only the key (+1000003) or
message seed (+2000003). Unwatermarked trials use the same prompt with generation
seed 20260721 + index. Other-user trials use the next registered watermarked
image, wrapping at the end of the selected range. Each trial uses the attack
parameters and random seed of the claim being tested.

In `summary.json`, `verification.by_condition` reports pooled ROC-AUC,
empirical TPR (%) at FPR ≤ 0.1%, and four separate AUCs. At 500 prompts the
pool contains 375 negatives per category, selected by the paper's fixed
SHA-256 split of prompt IDs. Each separate AUC uses all 500 negatives in
that category. Tied scores share a threshold. At 1,500 negatives at most
one false positive is allowed. `attack_avg` averages the nine attack results
with equal weight. Omit `--attacks` for Clean alone. Smaller runs need two
or more prompts and pool floor(3N/4) negatives per category.

The paper used archived GPU-generated messages. Newly generated images here
use the public CPU generator, so scores can differ even with identical prompt
IDs. Both use the same score aggregation and sampling protocol.

## Localization manifest

```bash
python scripts/evaluate.py localization --config configs/sd21.yaml --manifest edits.jsonl \
  --checkpoint checkpoints/locator_sd21.safetensors --degraded --output outputs/localization.jsonl
```


Supply one JSONL row per **edited image before global degradation**.
Paths can be absolute or relative to this manifest. Example:

```json
{"image":"edited/007000.png","mask":"masks/007000.png","editor":"splicing","ratio":0.3,"prompt_index":7000,"latent_seed":7005,"payload_seed":7042}
```

Use SD-Inpaint (`sd_inpaint`), BrushNet (`brushnet`), LaMA (`lama`) or
`splicing`, with target mask ratio 0.3 or 0.7. Supply the already edited
Splicing image obtained with the registered donor. For the public generator,
`payload_seed` defaults to the configured base plus prompt index. A row may
instead supply `payload` (the actual binary list), which takes precedence.
Both the edited image and its aligned mask must be 512 x 512.

Clean evaluates the supplied edit. With `--degraded`, brightness jitter (2),
Gaussian blur (radius 3), Gaussian noise (0.07), and JPEG (quality 30) are
applied independently. Use `degradation_seeds` keyed by attack name for an
explicit recorded seed override. Each condition reports per-image pixel AUC,
IoU, F1 and final BitAcc (fractions). Clean and Degraded summaries give equal
weight to each supplied editor/ratio/distortion condition. The complete
degraded paper protocol has 32 conditions with 400 images each. For a
larger clean-only sample, run a separate manifest without `--degraded`.

FLUX cross-fit localization requires the two fold checkpoints, a calibrated
FLUX map and the split produced by `scripts/prepare_data.py crossfit`.

## Runtime

```bash
python scripts/evaluate.py speed --config configs/sd21.yaml --branch both \
  --checkpoint checkpoints/locator_sd21.safetensors --output outputs/runtime.json
```

`speed --branch tf|ta|both` measures Proposed only. TA requires the final
TA checkpoint. Both branches share generation and inversion for each image.
Each row includes generation/embedding, inversion, decoding/localization
(including rectified decoding), Verify and E2E in seconds. Verify includes
inversion and decoding/localization; E2E additionally includes generation.

## Locator training manifest

`python scripts/prepare_data.py samples` converts aligned `.npy` arrays to NPZ
records. Relative paths are resolved from the manifest directory.

A stage-1 row contains `inverted`, `reference`, `target_latent`, and `mask512`.
A stage-2 or FLUX row contains `oracle_inverted`, `replay_inverted`,
`oracle_reference`, `replay_reference`, `target_latent`, and `mask512`. Latents
may have shape `(C,64,64)` or `(1,C,64,64)`.

For FLUX, include `prompt_index` and pass `--crossfit-split`, `--fold`, and
`--partition` to materialize disjoint fold-specific roots.

## Checkpoints and third-party assets

Model weights are intentionally excluded from Git. The loader accepts ordinary
PyTorch `.pt` files and inference-only `.safetensors` files. The final TA download link and checksum can be added here upon release.

The repository does not vendor Stable Diffusion, FLUX, SD-Inpaint, BrushNet,
LaMA, or the official DVRD initialization. Users must accept each project's
license and access terms. Editor outputs cross the repository boundary through
aligned images, masks, and latent arrays.

## Calibration provenance

`assets/sigma_sd21_10k.npy` has shape `(4,64,64)` and SHA-256
`22ef5df89889eecf58460739a4266d60abda3c760a74bd01ef7ebe9349dd573f`.
It stores the element-wise sample standard deviation (`ddof=1`) of the direct
error `inverted_latent - embedded_initial_latent`.

No FLUX map is bundled. The earlier experimental map used an indirect estimator
and must not be presented as equivalent. Regenerate a direct map with
`scripts/calibrate.py` before using the public FLUX configuration.

## Training the locator

Prepare standardized NPZ samples from aligned latent arrays:

```bash
python scripts/prepare_data.py samples \
  --manifest data/training_manifest.jsonl \
  --output data/stage1/DDIM
```

Create the registered FLUX two-fold prompt split:

```bash
python scripts/prepare_data.py crossfit \
  --output data/flux_crossfit.json
```

For SD2.1 stage 1, download the original DVRD checkpoint from the
[TAG-WM authors](https://huggingface.co/Suchenl/TAG-WM/blob/main/DVRD/checkpoints/trainsize-512_epochnum-100_totalstep-33400.pt).
Prepare disjoint training and validation roots by base prompt (95:5 for stage 1):

```bash
python scripts/train_locator.py \
  --config configs/locator.yaml \
  --profile sd21_stage1 \
  --checkpoint /path/to/original_tagwm_dvrd.pt \
  --val-roots /path/to/held_out/stage1
```

For stage 2, pass the stage-1 initialization with `--checkpoint`. The historical
record does not define one universal FLUX data-root path, so FLUX runs must pass
`--train-roots` (and normally `--val-roots`) together with `--profile
flux_crossfit` and the SD2 initialization checkpoint. Command-line values
override profile values.

To calibrate the experimental FLUX configuration with clean images, run from the repository root:

```bash
python scripts/calibrate.py \
  --config configs/flux.yaml \
  --prompts data/coco_prompts.json \
  --num 10000 \
  --output assets/sigma_flux_direct.npy
```
