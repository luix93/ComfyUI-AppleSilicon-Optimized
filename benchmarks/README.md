# Benchmark reports

- [ComfyUI 0.50.0 at `507b5830` (Dec 31)](m5-ultra-comfy050-dec31.md)
  compares node registration, exported workflows and tests with the last timed build.

- [MAGI-2 UniPC2 and Euler (Dec 31)](../integrations/magi2/UNIPC.md)
  compares the same 10-second Breakwater shot with Spark 12.5% at eight and 16 steps.

- [H3 query caching through 131,072 tokens (Dec 30)](m5-ultra-h3-131k.md)
  covers 59 byte comparisons on three PyTorch releases, including irregular
  lengths, protected rows and the sequence length of a 15-second 768p clip.

- [INT8 Metal Dense Attention on M5 Ultra (Dec 30)](m5-ultra-dense-default.md)
  compares the same workflows with the new setting off and on, including
  2048 × 2048 Krea 2, MOSS and Ideogram 4 images and shorter video probes.

- [New local models on ComfyUI 0.50 (Dec 29)](m5-ultra-comfy050-models-dec29.md)
  covers 20 workflows, Wan ID-V2V, SDForcer geometry, material maps,
  ImageSR math choices, real DFlash checkpoints and the on-device examples.

- [Spark Metal for H3 on the M5 Ultra (Dec 29)](m5-ultra-h3-spark-dec29.md)
  covers the 12.5% text-to-video experiment, saved controls, separate
  grouping and weighting tests, exact-row checks and audio differences.

- [MAGI-2 · Mac vanilla and optimized (Dec 29)](m5-ultra-magi2-dec29.md)
  covers 896 × 512 and 640 × 352, the bit-exact BF16 path, dense and spatial
  INT8, separate 10-second comparisons and RIFE timings.

- [ComfyUI after v0.50.0 (Dec 29)](m5-ultra-comfy0500-dec29.md) covers
  the 35 recurring workflows, extra model checks, the Lanczos change,
  MOSS and FLUX.3 acceleration, and Qwen decoding.

- [ComfyUI v0.47.1 (Dec 2)](m5-ultra-comfy0471-dec02.md): 35 cases repeat their bytes and the core changes no tested output; 13 stock-reference cases equal stock; Kitchen 0.2.42, `ops.py` and `llama.py` admissions; Flux token-chunking fallback; a heat-soak note on long jobs.

- [Pixal3D and Trellis 2 image-to-3D (Nov 13)](m5-ultra-pixal3d-nov13.md): multi-view crash on MPS fixed (118.5 s); single view 172.7 → 72.1 s and 299.3 → 118.1 s with stock bytes; MPS `bincount` fix and exact Metal bake kernels.

- [RelayVSR video upscaling (Nov 9)](m5-ultra-relayvsr-nov09.md): ×2 48.3 → 25.4 s, ×4 227.3 → 91.2 s on a 294-frame 864×480 clip, byte-identical to stock; batched window attention, bit-packed masked MPP kernel with block skipping, INT8 W8A16 kept in the keyframe DiT.

- [ComfyUI nightly `fca60fe7` (RelayVSR core, Nov 9)](m5-ultra-comfy-nightly-fca60fe7-nov09.md): 35 cases byte-identical to v0.44.2 on PyTorch 2.15; Kitchen 0.2.41, `ops.py`/`llama.py`/SeedVR2 VAE admissions, a YuE2 INT8 call repair, and the H3 and DiT stock-parity fixes (Z-Image, Flux.2, Ideogram 4, Krea2, LTX, Wan, Fibo 2.0 now byte-identical to stock).
- [PyTorch 2.15.0 (dev instance, Nov 9)](m5-ultra-torch215-nov09.md): 35 cases, every route byte-exact against PyTorch's path on 2.15; timings match 2.14.1 in a same-session A/B; native FP8 decode 2.3–44×; YuE2 −7%.
- [Opt-in INT8 attention](m5-ultra-int8-attention.md): general M5 kernel, real-activation errors, complete H3 5 s / 15 s and Wan 2.2 workflows, rejected designs.

- [SOL Metal hybrid on Dense Metal v3](m5-ultra-h3-hybrid-v3.md): same speed as v1, PSNR level with SOL Fast; `ASFP8_H3_HYBRID_DENSE=v1` restores prior bytes.
- [Nightly `7a283320` regression (dev instance, Oct 23)](m5-ultra-comfy042-nightly-oct23.md): 35 cases twice, all byte-identical to Oct 19; YuE2 Llama-guard repair; Fibo 2.0 added.
- [Fibo 2.0 stock baseline and exact route](m5-ultra-fibo2.md): Dev 88.49 → 31.87 s, Edit Turbo 16.19 → 6.61 s.
- [Updated ComfyUI 0.42.x regression](m5-ultra-comfy0421-smoke.md): reviewed source/Kitchen repairs, restored SDXL/Wan coverage, two-run timings and numerical scope.

- [MOSS exact route: joined CFG rows, INT8 tile schedule, tile32](m5-ultra-moss-exact-combo.md): default since October 23; 1024² 20.43 → 19.31 s byte-identical; exact rotate/quantize fusion screened and rejected.
- [MOSS CFG projection grouping](m5-ultra-moss-cfg-projections.md): byte-identical full-render comparisons, small/inconsistent gains, and a screened joined-state refinement; not promoted.

- [MOSS-specific dense attention tuning](m5-ultra-moss-attention-tuning.md): exact query tiles, INT8 preparation/layout changes, full-render comparisons and rejected candidates.

- [MOSS exact FC1/SiTU matrix-output fusion](m5-ultra-moss-ffn-epilogue.md): guarded opt-in kernel, full-render byte checks, small practical gains and rejected ConvRot fusion.

- [MOSS with H3 dense INT8 kernels](m5-ultra-moss-h3-dense.md): both dense variants, full-step 1024/1248 comparisons and numerical/visual tradeoffs; no SOL.

- [MOSS Kitchen-style INT8 Metal prototype](m5-ultra-moss-kitchen-int8.md): shared backend, independent FFN fusion, rejected end-to-end results and a standalone CUDA reference script.

- [MOSS SFT 1024² execution audit](m5-ultra-moss-execution.md): actual INT8 dispatch, redundant weight-cache cleanup and full-step results; no material new speed claim.

- [MOSS SFT 1.5 MP exact attention follow-up](m5-ultra-moss-15mp.md): 25/50-step timings, byte checks and profiling.

- [ComfyUI nightly c06bf5f5 regression](m5-ultra-comfy0413-nightly-smoke.md): 29 available cases run twice; YuE2/Flux.3 guard repairs, skipped checkpoints and upstream numerical changes documented.

- [ComfyUI v0.41.2 regression check](m5-ultra-comfy0412-smoke.md): 22 cases, two runs each; matched v0.40.0 outputs and stable warm timings.

The [current performance table](../README.md#latest-results--m5-ultra-80-gpu-cores)
is the short release summary. Each report records its own hardware, stack,
workflow, reference and timing boundaries. An exact refinement can preserve a
preceding optimized output without matching stock ComfyUI.

## Current stack and model reports

| Model / area | Reports |
|---|---|
| MOSS-Image SFT / Base | [Nightly stock baseline, exact fusions/caches, full-step byte comparisons](m5-ultra-moss-image.md) |
| ComfyUI v0.40.0 regression check | [23 cases, two runs each, prior-stack timing and tensor comparisons](m5-ultra-comfy040-smoke.md) |
| Full PyTorch 2.14.1 retest | [Models, compatibility and timings](m5-ultra-torch2141-retest.md) |
| SDXL / Z-Image | [2.14 production workflows](m5-ultra-torch214-production.md), [SDXL investigation](m5-ultra-sdxl-investigation.md) |
| Krea2 | [October exact tile and rejected attention experiments](m5-ultra-krea2-oct2026.md), [earlier exact work](m5-ultra-krea2-exact.md) |
| Ideogram 4 / H3 kernels | [QKV / FC1 exact fusion follow-up](m5-ultra-h3-fusions.md), [Exact matrix execution experiments](m5-ultra-h3-matrix-execution.md), [Hardware counters and occupancy](m5-ultra-h3-gpu-counters.md), [GPU profiling and exact K/V layout](m5-ultra-h3-attention-profile.md), [Exact attention pipeline screens](m5-ultra-h3-exact-attention-pipeline.md), [Long-clip exact attention follow-up](m5-ultra-h3-long-exact.md), [October kernel follow-up](m5-ultra-ideogram-h3-oct2026.md), [Ideogram baseline](m5-ultra-ideogram4.md) |
| Qwen3-VL 4B text generation | [Exact PyTorch decode acceleration, including synthetic multi-image input](m5-ultra-qwen3vl-decode.md), [large-image vision memory safeguard](qwen-vision-memory-safety.md) |
| BiRefNet / SDPose / Depth Anything 3 | [Warm preprocessing timings, exact SDPose refinement and DA3 multi-view compatibility](m5-ultra-vision-preprocessors.md) |
| SAM3.1 segmentation | [Repeated Metal compilation fix and exact refinement-reuse prototype](m5-ultra-sam3.md) |
| Qwen 2.1 | [Generation](m5-ultra-qwen21.md), [image edit](m5-ultra-qwen21-edit.md) |
| Flux.3 Klein | [Base/distilled, T2I/edit, exact refinements and prompt expansion](m5-ultra-flux3.md) |
| Flux.2 Klein | [Text-to-image and edit](m5-ultra-flux2-klein.md) |
| LTX 2.5 | [Baseline](m5-ultra-ltx25.md), [VAE and exact follow-up](m5-ultra-ltx25-followup.md) |
| Wan 2.2 | [Ordinary and Turbo LoRA workflows](m5-ultra-wan22.md) |
| SeedVR2 | [2.14.1 exact VAE follow-up](m5-ultra-seedvr2-vae2141.md), [video memory diagnosis](m5-ultra-seedvr2-video-memory.md) |
| YuE2 | [Initial pass](m5-ultra-yue2.md), [RoPE/full-song follow-up](m5-ultra-yue2-followup.md) |
| H3 optional attention | [Reference/guide switch and exact prefix attention](m5-ultra-h3-reference-attention.md), [INT8 QK / floating PV at 1024×512](m5-ultra-h3-floatpv.md), [Kitchen/dense/hybrid attention and morphing](m5-ultra-h3-kitchen-attention.md), [SOL/top-k](m5-ultra-h3-sol-topk.md) |
| H3 cache/token controls | [Adaptive Fast presets](m5-ultra-h3-token-dynamic.md), [Fast artifact fix](m5-ultra-h3-fast-token-fix.md), [presets](m5-ultra-h3-presets.md), [bundled runtimes](m5-ultra-h3-owned-runtime.md), [combined aggressive tests](m5-ultra-h3-sol-aggressive.md) |

## Historical experiments

[Historical README results and field notes](readme-history-2026-10.md) preserve
the longer narrative previously shown on the front page, including earlier M5
Max/Ultra comparisons, VAE/sampling sprints, rejected experiments and thermal
measurement lessons. Follow its named stack and reference rather than treating
old results as the current configuration.

Additional reports include [relaxed sprint 3](m5-ultra-relaxed-sprint3.md),
[relaxed sprint 4](m5-ultra-relaxed-sprint4.md),
[exact sampling sprint](m5-ultra-sampling-sprint2.md),
[H3 long query-cache](m5-ultra-h3-long-qcache.md),
[Sage-style attention](m5-ultra-h3-sage.md),
[recent methods](m5-ultra-h3-recent-methods.md), and
[SeedVR2 acceleration](m5-ultra-seedvr2-acceleration.md).

Benchmark media are research artifacts. Some JSON/log/script records retain
machine paths; see the [privacy audit](../docs/privacy-audit.md). Large tensors,
downloaded checkpoints and generated optional runtimes are not part of this
source release.
