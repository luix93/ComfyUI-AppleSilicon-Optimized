# ComfyUI v0.47.1: regression on the dev instance

December 2, 2026 · M5 Ultra 80 GPU / 256 GiB · macOS 27.0.1 · PyTorch 2.15.0 /
torchvision 0.29.2 / **Comfy Kitchen 0.2.42** · frontend 1.59.15 · templates
0.11.124.

**34 jobs (35 workflow/mode/preprocessor cases) completed twice. Every case
repeats its own bytes. v0.47.1 makes no numerical change to any tested
workflow, and the 13 stock-reference cases equal stock ComfyUI on this core.**

Three guards closed on this core and were reopened after review: the Kitchen
version list (Flux.3, MOSS), the `ops.py` hash (MOSS direct FFN) and the
`llama.py` hash (YuE2 exact RoPE). The repaired run is byte-identical to the
unrepaired run on the same core (471 tensors), and those routes are back at
their previous times.

Some long jobs measured 2–7% slower than on November 9. That is the machine,
not the core: see [Heat soak on this run](#heat-soak-on-this-run).

## Tested source and method

- **Core:** `v0.47.1` (`95dbea1f`), 150 commits after the last tested core
  `fca60fe7`. The range covers v0.45.0 through v0.47.1.
- **Packages:** Kitchen 0.2.41 → 0.2.42, frontend 1.58.5 → 1.59.15, templates
  0.11.103 → 0.11.124, embedded docs 0.5.16 → 0.5.18. Torch is unchanged.
- **Pack:** repository `main` at `9fbac6c` plus the uncommitted RelayVSR,
  Pixal3D / Trellis 2 and mesh-bake work, plus the repairs below.
- **References:** the [nightly `fca60fe7` run](m5-ultra-comfy-nightly-fca60fe7-nov09.md)
  (same torch). Fixtures, prompts, seeds, steps and inputs are the same.
- **Scope:** as before. H3 covers exact, *SOL Metal · fast* and *Dense Metal ·
  balanced*. Wan 2.2 covers the four-step Turbo workflow.
- **Order:** as-is run → static review of the core and Kitchen diffs → repairs →
  full rerun → stock-reference pass → RelayVSR and image-to-3D harnesses.
  As-is results are kept in `asis/`.

## Repairs

| Route | What changed upstream | Repair | As-is → repaired |
|---|---|---|---|
| Flux.3 | Kitchen 0.2.42: CUDA/HIP kernel work, `sol_attn` query offset and separate key length, HIP-only tiled INT8 weights, w3/w5 formats. The eager RoPE and AdaLN sources are byte-identical to 0.2.41 | Admit 0.2.42 | Base T2I 43.44 → **33.04 s**; 64-token expansion 41.67 → **10.16 s** |
| MOSS-Image | Kitchen 0.2.42, plus `ops.py`: VBAR pin tracking for `_v` modules only, w3/w5 formats, a `CombinedLinear` prefetch check, plain `input.dtype`. `QuantizedTensor.dtype` already is the original dtype, and the uncombined `linear_input_act`, `_eager_input_act` and non-VBAR cast paths are unchanged | Admit 0.2.42 and the new `ops.py` hash | SFT 1024² 34.08 → **18.84 s** |
| YuE2 exact RoPE | `llama.py`: generation only (`BaseGenerate.generate`, sampling penalties, token streaming, Ovis 2.5 and Qwen3-VL 2B configs). Attention, RMSNorm and RoPE are unchanged | Admit the new `llama.py` hash | Full song 38.52 → **31.60 s** (`rope_calls` 0 → 58,688) |
| Flux fast path (preventive) | `flux/layers.py` can build a block in token chunks (`CHUNK_TOKENS = 16384`) when the model sets `transformer_options["chunk_tokens"]`, used by the new UltraTex multi-view sequences | The fused path hands such calls back to stock (`_stock_chunks`); normal Flux, Flux.2 and Krea2 calls are unaffected | Unit test only; no UltraTex model here |
| Mesh-bake test | `_any_hit_rays_bvh` now takes a scalar `tmax` | The per-ray bound case runs only where stock still accepts a tensor | `test_any_hit_matches_stock` passes |

## What changed upstream

Reviewed with no effect on tested routes:

- **Model management:** DirectML removed. `synchronize()` now also covers MPS;
  its callers are cast-buffer resets, prefetch cleanup and the Wan 2.2 VAE
  strip loop, none of them inside a sampler step here. Wan Turbo: 30.54 s
  (30.36 s).
- **MiniMax H3:** the DiT was refactored for the new MiniMax-H3-Image model
  (`_run_blocks`, `_time_embedding`, PDD head grids). The block, attention and
  MLP forwards the pack fuses are unchanged, and H3's bytes are unchanged
  (9/9 in all three modes). The final-layer fusion already stood down on
  `fca60fe7` and still does.
- **Flux:** in-place `QKNorm.norm_rope_`, `SiLUActivation` using `mul_`,
  multi-view `view_grid`/`token_keep` in `flux/model.py`. Flux.2 equals stock
  on this core (9/9 and 11/11).
- **Mesh post-process:** BVH build dispatches to Kitchen's CUDA ops when
  present; new `BakeTextureFromViews`, multi-camera `RenderMesh`, JFA fill.
  The functions the pack replaces keep their results (kernel tests pass).
- **Fibo 2.0:** `to_qwen_grid` now calls `qwen_vl.smart_resize`; identical on
  119,232 sizes, and Fibo 2.0 equals stock (8/8, 10/10).
- **Text generation:** greedy penalties, pad token from the vocabulary, token
  streaming and a decode-time RoPE precompute for Qwen 3.5 / Qwen3-VL.
- **New, not in the suite:** PAN2, WeVisOne-VL, SenseNova rewrite, UltraTex,
  MiniMax-H3-Image, Video Deflicker / RAFT, Qwen3-1.7B, w3a8 / w5a8 INT8
  formats, `--force-output-rerun`, wavelet colour transfer.

## Timings

Warm second run, seconds.

| Workflow | `fca60fe7` (Nov 9) | v0.47.1 as-is | v0.47.1 repaired | Same bytes as `fca60fe7` |
|---|---:|---:|---:|---|
| SDXL · 896×1152 · 12 steps | 2.49 | 2.49 | 2.50 | 5/5 |
| Z-Image Turbo · 1024² · 8 steps | 3.49 | 3.44 | 3.45 | parity fix ¹ |
| Krea2 · 1448² · LoKr / no LoKr | 13.39 / 13.39 | 13.61 / 13.55 | 13.84 / 13.48 | parity fix ¹ |
| Krea2 · 1024² | 6.07 | 6.04 | 6.04 | parity fix ¹ |
| Flux.2 Klein 9B · T2I / edit | 2.30 / 4.67 | 2.46 / 5.03 | 2.41 / 4.94 ² | parity fix ¹ |
| Ideogram 4 · 1024² · 12 steps | 17.08 | 17.53 | 17.42 | parity fix ¹ |
| Qwen-Image 2.1 · T2I / edit | 12.62 / 22.80 | 12.61 / 23.21 | 12.55 / 23.06 | 4/4 · 5/5 |
| YuE2 · 8 s / full song / Mothersuperior | 5.39 / 32.26 / 20.19 | 6.16 / 38.52 / 24.55 | **5.24 / 31.60 / 19.89** | 3/3 each |
| LTX 2.5 · diffusion / convolutional VAE | 44.94 / 30.89 | 46.31 / 33.66 | 46.04 / 33.53 ² ³ | parity fix ¹ |
| H3 exact | 148.87 | 158.97 | 158.61 ³ | 9/9 |
| H3 SOL Metal · fast / Dense Metal · balanced | 114.03 / 133.19 | 117.58 / 138.93 | 117.52 / 138.14 ³ | 9/9 each |
| Wan 2.2 Turbo | 30.36 | 31.24 | 30.54 | parity fix ¹ |
| SeedVR2 image / 120-frame video | 45.03 / 123.55 | 45.01 / 124.81 | 44.80 / 126.32 ³ | 3/3 each |
| Flux.3 distilled · T2I / edit | 5.90 / 12.79 | 7.40 / 15.19 | **5.77 / 12.71** | 6/6 · 8/8 |
| Flux.3 Base · T2I / edit / 64-token expansion | 33.15 / 70.85 / 10.10 | 43.44 / 86.26 / 41.67 | **33.04 / 75.26 ³ / 10.16** | 6/6 · 8/8 · 8/8 |
| MOSS SFT / Base 1024², SFT 1248² | 18.99 / 19.59 / 29.95 | 34.08 / 34.54 / 50.78 | **18.84 / 19.47 / 29.84** | 8/8 each |
| Fibo 2.0 Dev / Edit Turbo | 31.32 / 6.28 | 31.54 / 6.27 | 31.64 / 6.35 ⁴ | parity fix ¹ |
| Preprocessors (BiRefNet, SDPose, DA3 mono / multi-view) | 0.73 / 1.45 / 0.41 / 0.12 | 0.73 / 1.44 / 0.41 / 0.12 | 0.74 / 1.45 / 0.41 / 0.11 | ✓ |

¹ The November 9 suite predates the pack's own
[stock-parity fix](m5-ultra-comfy-nightly-fca60fe7-nov09.md#dit-routes-made-stock-exact),
which intentionally changed these families' bytes. Where a post-fix run on
`fca60fe7` exists (Z-Image, Flux.2 T2I, Ideogram 4, Krea2 1024², LTX
diffusion, Wan Turbo, Fibo 2.0 Dev), v0.47.1 reproduces it exactly: 75 of 75
tensors. All of them equal stock on this core; see below.

² Flux.2 and LTX carry the cost of that fix (about 3–5%), as measured on
November 9: post-fix steps on `fca60fe7` were 0.539 s (Flux.2) and 1.25 /
4.93 s (LTX stages); today 0.535 s and 1.23 / 4.91 s.

³ Heat soak, next section. LTX conv on a cool machine: 32.10 s.

⁴ Confirm run. The suite's own run was an outlier at 6.86 s (as-is 6.27 s).

## Stock parity on this core

Each ungated fast family was run once more with its fast modules disabled
(`ASFP8_DISABLE`) and compared with the suite's result. For LTX and Wan the
reference disables only the DiT module, as on November 9. The reference keeps
the pack's shared kernels (attention routing, FP8/INT8 linear, VAE), so the
loop times below are the cost of ComfyUI's own DiT block code on this core,
not a full stock launch.

| Workflow | Modules off | Same bytes | Sampling loop, pack → reference (s) |
|---|---|---|---:|
| SDXL | `sdxl_geglu`, `vae_slice_attn_mps` | 5/5 | 2.16 → 2.17 |
| Z-Image Turbo | `lumina_attn_fast`, `rope_fast`, `vae_slice_attn_mps` | 5/5 | 3.15 → 3.86 |
| Flux.2 Klein T2I / edit | `flux_attn_fast`, `rope_fast`, `vae_slice_attn_mps` | 9/9 · 11/11 | 2.14 → 2.40 / 4.61 → 5.16 |
| Ideogram 4 | `ideogram_fast`, `rope_fast` | 9/9 | 17.08 → 24.69 |
| Qwen-Image 2.1 T2I | `qwen21_fast` | 4/4 | 11.80 → 13.83 |
| Krea2 1448² / 1024² | `krea2_attn_fast`, `krea2_ffn_pair`, `rope_fast` | 4/4 · 4/4 | 12.69 → 16.01 / 5.69 → 7.21 |
| LTX 2.5 diffusion VAE (stage 1 / 2) | `ltx_fast` | 21/21 | 9.85 → 10.88 / 14.73 → 16.35 |
| LTX 2.5 convolutional VAE (stage 1 / 2) | `ltx_fast` | 21/21 | 9.92 → 10.84 / 15.79 → 16.41 |
| Wan 2.2 Turbo (high / low noise) | `wan_fast` | 19/19 | 13.66 → 14.50 / 13.66 → 14.55 |
| Fibo 2.0 Dev / Edit Turbo | `fibo2_fast`, `lumina_attn_fast`, `rope_fast` | 8/8 · 10/10 | 30.54 → 41.22 / 5.50 → 6.13 |

Loop times are the median step after the first, times the step count; the
reference runs are single cold runs.

Flux.3, MOSS and YuE2 ran with their routes closed in the as-is pass and open
in the repaired pass, with identical bytes; the Timings table gives both.

A first attempt at this pass was invalid for 11 of the 13 cases: the suite's
runners strip every `ASFP8_*` variable, so `--env ASFP8_DISABLE=…` was dropped
and the pack was compared with itself. The runners now keep the keys given
with `--env` (as the November 9 audit copies did), and `cmp_stock.py` rejects
a reference whose server log still shows every pack module. The discarded
runs are in `invalid-stock/`.

## Unpatched ComfyUI on this core

The same workflows on ComfyUI v0.47.1 with the pack not loaded
(`--config stock`: no pack symlink, same launch flags, same machine and
session, second run of two). These are end-to-end warm times.

| Workflow | Unpatched | Pack | Gain |
|---|---:|---:|---:|
| SDXL 1024² | 2.57 s | 2.50 s | 1.03× |
| Z-Image Turbo | 7.81 s | 3.45 s | 2.26× |
| Krea 2 (LoKr) | 27.43 s | 13.84 s | 1.98× |
| Krea 2 | 27.52 s | 13.48 s | 2.04× |
| Flux.2 Klein T2I | 5.60 s | 2.41 s | 2.32× |
| Flux.2 Klein edit | 9.22 s | 4.94 s | 1.87× |
| Ideogram 4 | 43.32 s | 17.42 s | 2.49× |
| Qwen-Image 2.1 T2I | 28.80 s | 12.55 s | 2.30× |
| Qwen-Image 2.1 edit | 49.88 s | 23.06 s | 2.16× |
| YuE2 8 s | 179.60 s | 5.24 s | 34× |
| LTX 2.5 (diffusion upscale) | 90.64 s | 46.04 s | 1.97× |
| LTX 2.5 (conv upscale) | 50.99 s | 33.53 s | 1.52× |
| MiniMax H3 exact | 258.15 s | 158.61 s | 1.63× |
| Wan 2.2 Turbo | 44.88 s | 30.54 s | 1.47× |
| SeedVR2 image | 64.94 s | 44.80 s | 1.45× |
| Krea 2 1024² | 15.36 s | 6.04 s | 2.54× |
| SeedVR2 video, 120 frames | stopped by the memory guard (69 GiB before sampling) | 126.32 s | — |
| YuE2 full song | 2319.70 s | 31.60 s | 73× |
| YuE2 Mothersuperior | 920.33 s | 19.89 s | 46× |
| Flux.3 distilled T2I | 12.03 s | 5.77 s | 2.09× |
| Flux.3 distilled edit | 21.78 s | 12.71 s | 1.71× |
| Flux.3 base T2I | 69.59 s | 33.04 s | 2.11× |
| Flux.3 base edit | 118.73 s | 75.26 s | 1.58× |
| MOSS SFT 1024² | 68.91 s | 18.84 s | 3.66× |
| MOSS base 1024² | 69.71 s | 19.47 s | 3.58× |
| BiRefNet, 4 frames | 21.54 s | 0.74 s | 29× |
| SDPose + detector | 3.13 s | 1.45 s | 2.17× |
| DA3 Mono Large | 0.46 s | 0.41 s | 1.12× |
| DA3 Base multi-view | crashes (Metal matmul dtype assertion) | 0.11 s | — |
| Flux.3 base, prompt expansion | 130.87 s | 10.16 s | 13× |
| MOSS SFT 1248² + prompt | 92.35 s | 29.84 s | 3.10× |
| Fibo 2.0 T2I | 87.91 s | 31.64 s | 2.78× |
| Fibo 2.0 Edit Turbo | 16.19 s | 6.86 s | 2.36× |

The pack is faster in every workflow and in every timed stage; the one stage
that looked slower (Krea 2 VAE decode, 0.74 → 0.96 s) varies 0.72–0.96 s
between runs on both sides. Two unpatched runs do not finish: SeedVR2 at 120
frames trips the harness memory guard, and DA3 Base multi-view hits the Metal
dtype assertion the pack avoids.

Unpatched ComfyUI loads the text encoder on the CPU, so these outputs differ
from the pack's from the conditioning on (SDXL: 1 of 5 hashed tensors
identical). Byte parity is measured with the modules-off references in the
section above, not here. The CPU text encoder is also a large part of some
rows: MOSS spends 21 s in it per new prompt, and the YuE2 rows are almost
entirely its language model.

A user workflow outside the suite (MOSS SFT, 8-step DMD2 LoRA, skip-layer
guidance, cfg 1, 9:16 at 1 MP), three runs each:

| State | Sampling loop | End to end |
|---|---:|---:|
| Unpatched | 7.49 s | 28.72 s (20.98 s text encoder) |
| Pack before the guard repair | 5.24 s | 6.90 s |
| Pack | 2.80 s | 4.41 s |

The two pack states give identical bytes (8 of 8 tensors).

## Heat soak on this run

H3, LTX conv, Flux.3 Base edit and the SeedVR2 video measured 2–7% slower than
on November 9. The cause is the machine's state today, not v0.47.1:

- **Same session, previous core.** With `fca60fe7` checked out in the same
  instance, H3 exact ran 6.50 s/step for about 100 s, then slowed. Its second
  run averaged 7.16 s/step (loop 143.1 s). v0.47.1 shows the same shape: 6.50
  s/step, then 7.33 s/step in the second run (loop 146.6 s). On November 9
  the second run held 6.85 s/step throughout.
- **Cold single runs** (loop seconds): `fca60fe7` 130.9, v0.47.1 with the old
  `ops.py` 130.7, v0.47.1 131.7 after a pause and 136.5 immediately after
  another run.
- **Same pack, same core.** Flux.3 Base edit: first run 1.39 s/step flat
  (November 9: 1.40); second run climbs from 1.39 to 1.52.
- Bytes are identical in every one of these runs.

The pattern is full speed for roughly 100 s of sustained GPU load, then an
8–10% drop. Jobs that stay under that (most of the suite) match November 9.
`pmset -g therm` records no thermal warning, so this report does not claim a
cause; `sudo powermetrics --samplers thermal,gpu_power` during a long H3 run
would show whether the GPU is being power-limited.

## RelayVSR and image-to-3D

These are outside the smoke suite and were rerun with their own harnesses.

| Workflow | November | v0.47.1 | Bytes |
|---|---:|---:|---|
| RelayVSR ×2 · 294 frames 864×480 | 25.40 s | 25.29 s | latent and frames equal the November hashes |
| RelayVSR ×4 | 91.17 s | 92.97 s | latent and frames equal the November hashes |
| Pixal3D multi-view ⁵ | 116.1 s | 124.4 s | 39 outputs equal the stock-path reference |
| Pixal3D single view ⁵ | — | 75.7 s | 34 outputs equal the reference |
| Trellis 2 single view ⁵ | 108.5 s | 111.2 s | 32 outputs equal the reference |

⁵ Launched with `--use-pytorch-cross-attention`, single cold runs. As in
November, the first differing node is `RemeshMesh`, which is nondeterministic
in stock; everything up to the texture VAE decode matches. The extra seconds
sit in the first sampler and the upsample stage (model loading), not in the
bake kernels.

`diagnostics/relayvsr/v0471-*`, `diagnostics/pixal3d/v0471-*`.

## Pack tests

Run against the v0.47.1 core.

| Suite | Result |
|---|---|
| Default, PyTorch 2.15.0 | 1833 passed, 284 skipped |
| GPU extensions on (`ASFP8_DIT_EXT`, `INT8_EXT`, `FP8_EXT`, `FP8_SGEMM`), 2.15.0 | 2065 passed, 52 skipped |
| Default, PyTorch 2.14.1 (backup venv) | 1825 passed, 292 skipped |

Before the repairs the default suite had 1 failure (the mesh-bake any-hit
test, from the core's scalar `tmax`) and the YuE2 RoPE test skipped behind
the closed `llama.py` guard. `install.py --check` reports the reviewed
2.15.0 / 0.29.2 build as ready.

## Not covered

The models new in this range (see above), Qwen3-VL prompt generation, and the
Flux token-chunking fallback beyond its unit test.

## Data

`diagnostics/comfy0471-smoke/`: `summary.json`, per-family
`<label>-results.json`, the as-is pass in `asis/`, the stock-reference pass
(`jobs-stock.json`, `<label>-off-results.json`, `stock-parity.json`,
`stock-steps.json`, `cmp_stock.py`), the post-fix comparison (`cmp_audit.py`), and the heat-soak
runs (`h3-exact-oldcore*`, `h3-bis-*`, `*-oldpack`, `*-confirm`). The unpatched
pass is `jobs-truestock.json`, `<label>-stock-results.json`, `truestock.json`
and `cmp_truestock.py`; the user MOSS graph is `moss/user-dmd2-*`.
