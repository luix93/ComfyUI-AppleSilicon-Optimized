# Spark Metal for MiniMax H3 on the M5 Ultra

**December 29, 2026 · experimental, opt-in.** The 12.5% recipe completed
both standard H3 text-to-video jobs with audio. It ran on all 630 eligible
attention calls per job and kept the other 370 dense. Both jobs retained
the existing seed, prompt, model, schedule and resolution. No control
workflow was rerun.

[Load the workflow](../workflows/h3_spark.json) · [API](../workflows/api/h3_spark.api.json) ·
[Controls](../docs/h3-acceleration.md#spark-metal-for-standard-h3-video) ·
[Machine-readable results](data/h3-spark-dec29.json)

## Scope of the measurements

Apple M5 Ultra with 80 GPU cores and 256 GiB unified memory, macOS 27.0.1.
Spark ran under PyTorch 2.15.0, ComfyUI `cf82f2ac` after v0.50.0.
The workflow uses `minimax_h3_fl2va_pruned_int8_convrot`,
`qwen3vl_32b_minimax_h3_int8_convrot`, the FP16 video VAE and FP32 audio VAE.
A slow push toward a desk tests relative motion, straight edges and fine
detail. The two jobs use 864 × 480 at 24 fps, 20 res_multistep steps, the
simple schedule, denoise 1 and seed 812764035. Both optional frames are empty.
The inputs match across the relevant runs by SHA-256 for text tags, encoded
conditioning and initial noise. This scene uses 150 text tokens. The
59-token exact regression from December uses a different scene and is excluded.

The [same-core December checks](m5-ultra-comfy0500-dec29.md) supply SOL fast
and Dense balanced at 124 frames. The matching exact references and Dense
protected/full comparisons come from the [October INT8 experiments](m5-ultra-int8-attention.md)
on PyTorch 2.14.1 and ComfyUI `7a283320`. Exact here means the optimized pack
using full attention on the same quantized model. A matching unmodified
ComfyUI reference was unavailable. No 362-frame SOL timing was inferred.

## What was measured

### Workflow timing

All times are seconds. The loop starts after loading and includes all
20 denoising steps. Node time includes preparation inside the sampler.
Prompt to MP4 uses ComfyUI's execution events and excludes server startup.
Spark ran **once per length in a fresh worker**. The archived jobs were
warm. Compare sampler loops first.

| Frames | Route | Sampler loop | Sampler node | Prompt to MP4 | Cache state |
|---:|---|---:|---:|---:|---|
| 124 | Optimized exact, October | 133.70 | 133.75 | 145.07 | warm |
| 124 | SOL fast, December | 115.80 | 115.87 | 128.29 | warm |
| 124 | Dense balanced, December | 132.55 | 132.70 | 144.92 | warm |
| 124 | Dense protected, October | 120.97 | 121.05 | 132.19 | warm |
| 124 | Dense full, October | 112.17 | 112.26 | 123.35 | warm |
| 124 | **Spark 12.5%** | **107.09** | 116.52 | 145.26 | cold |
| 362 | Optimized exact, October | 766.71 | 766.81 | 799.65 | warm |
| 362 | Dense protected, October | 629.34 | 629.46 | 662.04 | warm |
| 362 | Dense full, October | 555.96 | 556.08 | 588.57 | warm |
| 362 | **Spark 12.5%** | **532.93** | 535.03 | 577.38 | cold |

The 124-frame loop saved **19.9%** relative to the October exact row.
The other identical-output exact run took 131.51 s, giving **18.6%**.
The Spark loop was **7.5% shorter** than the same-core SOL row. SOL's
median protected step was 7.63 s against Spark's 6.65 s. Those steps are
dense in both, evidence that conditions differed. An earlier SOL run took
102.89 s. Spark took **4.1% longer** against that older measurement.
A repeatable short-clip speed lead over SOL remains unproven.

The 362-frame Spark loop saved **233.78 s (30.5%)** against optimized exact,
**96.41 s (15.3%)** against Dense protected and **23.03 s (4.1%)** against
Dense full. In the new run the median protected step was 41.34 s and the
median active step was 20.60 s. Core and Torch versions differed from
October. These are observations on one scene and seed, with no paired
reruns or uncertainty interval.

| Spark detail | 124 frames | 362 frames |
|---|---:|---:|
| Video decode | 10.54 s | 33.77 s |
| Audio decode | 0.42 s | 0.67 s |
| Write MP4 | 0.64 s | 1.52 s |
| Peak MPS driver allocation sampled at step callbacks | 50.28 GiB | 56.87 GiB |
| Time spent saving diagnostic activations inside the loop | 0.166 s | 0.420 s |

Peak driver allocation includes the rest of the model and allocator caches.
It excludes unsampled transients and later decode. First-use compilation,
the device check and diagnostic capture time remain in the measured loops.

### Picture and sound

These comparisons use the same-length October exact MP4. RGB PSNR uses
decoded 8-bit RGB at range 255, averaged in squared-error space. P10 is
the tenth percentile of frame PSNR. YUV PSNR and SSIM use FFmpeg's aggregate
planes. Temporal RMSE compares successive RGB differences in [0,1] units.
Audio error is relative waveform L2 on decoded stereo AAC, aligned from the
first sample with no gain adjustment. Higher PSNR and SSIM indicate closer
agreement. Lower temporal and audio error indicate closer agreement.

| Frames | Route | RGB dB | P10 dB | YUV dB | SSIM | Temporal RMSE | Audio error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 124 | SOL fast | 17.03 | 16.29 | 20.16 | 0.752 | 0.0426 | 29.4% |
| 124 | Dense balanced | 18.67 | 17.08 | 21.73 | 0.813 | 0.0436 | 18.5% |
| 124 | Dense protected | 26.52 | 24.84 | 29.65 | 0.937 | 0.0291 | 6.6% |
| 124 | Dense full | 18.23 | 16.84 | 21.28 | 0.805 | 0.0434 | 25.9% |
| 124 | **Spark 12.5%** | **20.75** | 19.51 | 24.03 | 0.838 | 0.0396 | 23.1% |
| 362 | Dense protected | 34.86 | 34.57 | 38.26 | 0.981 | 0.0068 | 38.0% |
| 362 | Dense full | 18.17 | 18.04 | 21.26 | 0.782 | 0.0133 | 55.6% |
| 362 | **Spark 12.5%** | **21.27** | 20.15 | 24.49 | 0.845 | 0.0133 | 47.0% |

**Use Dense protected if reproducing the exact composition matters.**
Spark scored 3.72 dB above the same-core SOL export in RGB on the short shot.
At 1.67 s the globe and vase switch sides between the optimized exact
reference and Spark. The Spark clip keeps their placement consistent during
the camera move. On the long shot, Dense protected held much closer to
the reference. Spark also moved farther from the reference audio than
Dense protected on both shots. A synthetic studio scene cannot establish
quality on faces, dialogue, fast cuts or complex action.

Before encoding, Spark frame PSNR was 20.69 and 21.23 dB. The video latent
relative errors were 30.7% and 31.4%. All measured output tensors were
finite. The two stereo waveforms contained 165,600 and 482,400 samples
per channel at 32 kHz, matching the references. The long soundtrack ended
8.3 ms before the last video frame's display interval ended, also matching
the archive. The short exact and Spark versions both contain piano-like
tones despite the room-ambience prompt. Audio spectral relative L2
(Hann window 1024, stride 256, uncompressed) was 19.2% and 42.2%.

### Isolated attention

Each archived BF16 Q/K/V capture has all 56 heads from a two-step run.
The capture hook did not save its exact ordinal or scale. These replays
assume the standard 128-channel scale. The table reports a **complete
attention call**, including planning, layout, protected rows and the output
scatter. Warm medians use seven shuffled rounds for Spark and five for
the earlier SOL measurements. Every row of the complete-tile interior is
compared with chunked dense SDPA. Each head contributes one relative
Frobenius error to the mean and P95.

| Route | 15,549 tokens ms | Mean / P95 error | 44,691 tokens ms | Mean / P95 error |
|---|---:|---:|---:|---:|
| SOL fast | 16.18 | 17.67 / 30.37% | 102.21 | 15.28 / 28.07% |
| Original order, mean tail, 12.5% | 13.99 | 18.49 / 28.63% | 93.18 | 15.65 / 26.14% |
| Original order, weighted tail, 12.5% | 14.11 | 14.35 / 24.80% | 92.90 | 11.90 / 20.77% |
| Grouped, mean tail, 12.5% | 15.67 | 13.28 / 20.75% | 96.64 | 11.53 / 18.12% |
| Spark 10% | 14.59 | 14.18 / 23.77% | 89.57 | 12.56 / 20.04% |
| **Spark 12.5%** | **15.80** | **12.58 / 20.30%** | **96.86** | **11.09 / 17.72%** |
| Spark 15% | 16.42 | 11.49 / 18.78% | 104.43 | 9.92 / 16.39% |
| Spark 20% | 18.36 | 9.44 / 16.49% | 118.86 | 8.12 / 13.98% |

Whole-tensor L2 at 12.5% was 13.60% and 11.07%, against SOL at 14.70% and
12.83%. Weighting alone had lower whole-tensor errors (12.23%, 10.15%)
despite worse mean and P95 per-head errors. Large heads dominate the
whole-tensor metric. Forcing each query's own tile inside the budget or
using a whole-sequence anchor brought no consistent improvement. The
10% and 20% presets have attention-level evidence only.

A separate synchronized profile on the long capture spent 63.62 ms on the
attention kernel and 23.67 ms on the protected rows. Packing took 3.30 ms
and ranking 1.92 ms. Profiling added barriers, so these numbers should not
be added to the warm medians. Direct M5 fragment packing alone preserved
output hashes for all six matched comparisons in a prior layout experiment.
The shipped probability arithmetic is a further approximate change.

### Other layers on the new trajectories

Five calls per duration were sampled at zero-based (step, block) pairs
(4,2), (4,24), (9,14), (12,37) and (17,49). Eight heads per call were
saved while rendering. These observations are correlated samples from one
scene. They provide no independent prompt coverage.

| Metric at 12.5% | 124 frames | 362 frames |
|---|---:|---:|
| Median selected video mass, plain → grouped | 56.31 → 75.74% | 55.95 → 82.26% |
| Median selected all-key mass, plain → grouped | 59.02 → 81.11% | 56.95 → 82.29% |
| Grouped skipped log-mass MAE, uniform → weighted | 1.967 → 1.520 | 6.792 → 5.906 |
| FP32 mean error, plain → Spark | 20.17 → 13.32% | 18.47 → 10.12% |
| Metal mean error, SOL → Spark | 18.28 → 13.45% | 17.76 → 10.71% |
| Metal P95 error, SOL → Spark | 36.22 → 26.13% | 34.16 → 20.36% |
| Metal worst head, SOL → Spark | 44.32 → 33.39% | 61.62 → 28.20% |

The FP32 control uses 64 midpoint query rows per head against all keys.
Video mass is evaluated by normalizing the complete video tile logits
directly with softmax. Protected edges are included only in all-key mass.
No heads were dropped. The skipped log-mass errors are in natural logs.
Highly concentrated late-layer scores can inflate this measure. Metal
errors use all interior query rows for each retained head.

On the long samples grouped 10% beat plain 20% in both median video mass
(78.05% versus 68.65%) and mean FP32 error (11.61% versus 14.35%).
On short samples it lost narrowly on both. The short FP32 P95 at 12.5%
also moved from 34.28% to 36.13% versus plain selection. This is why the
example uses 12.5% and the choices remain experimental. There is no
multi-scene warm speed or quality guarantee.

Only the Spark candidate workflows ran. The helper also replayed earlier
attention algorithms on saved tensors. The final code adds diagnostic
cleanup and logging changes after the two runs. Kernel and planner hashes
match both measurements. Four legacy SOL configurations reproduced the
pre-change output bytes and route counts. The H3 and related M5 attention
suite passed 1,079 tests and the node UI passed 16 tests.

## What the backend computes

This M5 adaptation implements Spark-Reblock and Spark-Reweight from
[Tang et al., Spark-H3, Algorithm 1 and section 3](https://arxiv.org/html/2611.24256v1#S3).
The Apple-specific choices below matter when comparing it with the paper.

* For each head, sample one query per 64 true video rows at midpoint positions
  in a 3D Hilbert traversal. Estimate the uncentered second moment in FP32.
  Order channels by energy, add a ridge of 0.001 times the mean diagonal,
  and use the first 32 columns of its Cholesky factor in the original channel
  order. The full-rank and cheaper controls remain in the replay tools.
* Normalize projected video keys. In each recursive partition, take 32
  equidistant landmarks, seed two dissimilar centers and refine them twice.
  Two radix passes over 16-bit direction scores divide the rows at the
  required whole-tile capacity. Stable ties preserve original row order.
  One permutation per head is shared by Q, K and V. Only complete video
  tiles move. A degenerate factorization retains identity order for its head.
* Score 64-row query and key means with the supplied attention scale. Select
  the highest scoring video tiles with deterministic ID ties, rounding up
  the budget. The original spatial neighborhood has no privileged status
  after reordering. Text, audio and incomplete boundary tiles are additional
  full-token keys. Their queries run separate dense attention over the
  unmodified sequence. Tails of 1–8 rows stay separate to preserve MPS rounding.
* The anchor is the mean of the **true video queries** including aligned-out
  video rows. Within each tile compute `z = scale × K × anchor`, `w = softmax(z)`,
  `K* = Σ wK`, `V* = Σ wV` and `m = exp(−Σ w log w)`. For each skipped tile,
  multiply that representative's exponential score by `m` in both numerator
  and denominator. For the anchor query this preserves both sums in real
  arithmetic. Selected tiles never also contribute a representative.
* The pack kernel gathers BF16 rows once per packing pass, builds route means
  and summaries, and writes INT8 K/V directly in M5 fragment order. Selected
  QK and PV products accumulate in INT32. Per-tile probabilities quantize to
  0–127, with the unrounded denominator retained. Summaries use INT8 keys and
  FP16 value products. The two contributions share FP32 normalization and a
  centered V baseline. The final BF16 store scatters to the original row.
  Only grid indices, device constants, the device check and shader libraries
  persist. Orders, bitsets and summaries are invocation-local.

### Geometry and memory

| Packed rows | True video starts | Reordered interval | Complete video tiles | Selected per video tile | Individual pairs overall | Temporary estimate |
|---:|---:|---|---:|---:|---:|---:|
| 15,549 | 564 | [576, 15488) | 233 | 30 | 19.90% | 2.10 GiB |
| 44,691 | 1,356 | [1408, 44672) | 676 | 85 | 18.23% | 6.13 GiB |

Individual pairs include all protected rows and columns in the routed calls.
They are counted on the GPU. The log reads cumulative counters only at run end.
The memory estimate includes conservative layout copies, rank-128 diagnostic
headroom and a routing-map allowance. Auto applies the existing SOL budget,
at most 1/8 of physical memory and half of safe available headroom. It is
checked per call. A 262,144-token input is the indexing ceiling and would need
a 42.40 GiB conservative budget for 56 heads, above Auto on this machine.

## Replaying without a render

The benchmark accepts a weights-only PyTorch archive containing three
BF16 tensors in `[1, H, T, 128]` order. A dictionary with `qkv`, `start`, `grid`
and `scale` also works. The grid is the latent patch grid, and start is the
first **unaligned** target video row. For example, from the pack directory
with the M5 ComfyUI environment active, run

```sh
python dev/bench_h3_spark.py qkv-15549.pt --grid 37 15 27 --start 564 --sol --ablate --ratios .125 --rounds 7
python dev/bench_h3_spark.py qkv-44691.pt --grid 107 15 27 --start 1356 --ratios .10 .125 .15 .20
H3_SPARK_GPU=1 python -m pytest -q tests/test_h3_spark.py
node --test tests/test_h3_nodes_ui.mjs
```

The utility samples query rows to bound reference memory. Its timers include
the complete attention call. The archived table above used all interior
rows for Metal error. The large captured tensors are local diagnostics and
are excluded from the release. [CPU reference](../dev/h3_spark_reference.py) ·
[Metal backend](../_patches/h3_spark_mps.py) · [GPU and policy tests](../tests/test_h3_spark.py)
