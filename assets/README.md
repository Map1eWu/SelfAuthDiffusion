# Calibration asset

The bundled SD2.1 array is an element-wise sample standard deviation of clean
inversion error, using `ddof=1` and the direct error
`inverted_latent - embedded_initial_latent`.

| File | Shape | SHA-256 |
|---|---|---|
| `sigma_sd21_10k.npy` | `(4, 64, 64)` | `22ef5df89889eecf58460739a4266d60abda3c760a74bd01ef7ebe9349dd573f` |

The research script documents a 9,999-image invocation in the `10000` output
directory; no sidecar manifest was retained with the original array. The hash,
estimator, and source script are therefore the authoritative provenance.

No FLUX map is bundled. Earlier FLUX experiments used a legacy map that
was derived indirectly as `std(z_A - z_B) / sqrt(2)` after merging 5,000 and
4,999 samples, rather than by the direct estimator above. To avoid presenting
the two assets as equivalent, regenerate a direct FLUX map with
`scripts/calibrate.py` and save it as `assets/sigma_flux_direct.npy`.

The final TA checkpoint is separate from this source tree. Its download link
and SHA-256 checksum can be added when the weights are released.
