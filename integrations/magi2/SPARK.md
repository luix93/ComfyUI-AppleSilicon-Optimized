# MAGI-2 Spark attention on the M5 Ultra

**Breakwater finished in 9m 53.1s from prompt to MP4.** At the same 12.5% video budget Spark ran 5.22 s (0.89%) slower than spatial attention. It saved 359.7 seconds versus dense INT8. This single paired observation is useful for estimating runtime. Small timing differences can be ordinary run-to-run variation.

**For a fast preview of this shot, choose workflow 28.** Its luma error against BF16 was 57.0% lower than spatial 12.5%. On average it was also closer to BF16 than spatial 50% and saved 190.4 seconds against that preset. Dense INT8 remained the closest alternative to BF16. For a visual check, pause near frame 33 (2.56 s) and compare the direction of the scaled creature’s head at impact.

## Try it in ComfyUI

Open **Workflows → 00 MAGI-2 → 28 Breakwater Spark 12.5 percent 896**. The optional **29 Canyon Spark 17.5 percent 896** uses more full-detail tiles per query. Add it with `--only 29`. Of these two, only 28 has a full render measurement. The [eight-step comparison](UNIPC.md) reuses the Spark settings of 28. Both presets use the same local checkpoints and audio decoder as their controls.

- In an existing dense INT8 graph, connect **Metal options (M5) → Accelerate existing INT8 → Spark attention (M5 Ultra) → Load transformer**. Keep INT8 attention on, video_tiles off and reuse Off. The BF16 companion is optional and goes before Spark.
- Enable the Spark node and set **tile_percent** there. The percentage is per query tile and head in the 36 inner layers. It excludes text, audio, summaries and the outer layers. Change **enabled** to Off or set 100% to return to the incoming dense INT8 provider.
- The new selector defaults to Off when added manually. All 27 earlier workflows are unchanged. This option is approximate and can change motion, framing, detail and audio. For the established BF16 controls use 15 or 18.
- The console reports the selected tile count on layer 2. Short or unsupported grids use dense INT8. A mismatched Metal source or conflicting selector produces a setup error.

[Workflow 28](workflows/28%20Breakwater%20Spark%2012.5%20percent%20896.json) · [Workflow 29](workflows/29%20Canyon%20Spark%2017.5%20percent%20896.json) · [Installation](README.md) · [Native clip timings](results/spark/breakwater.csv) · [Frame comparisons](results/spark/frames.csv)

## Matched Breakwater clip

896 × 512 at 12.5 fps, 125 native frames, 16 steps, seed 370, INT4 ConvRot weights, the original Breakwater prompt and the same Qwen encoder and decoders. One new MP4 and four archived exports, with matching prompt and sampler settings. The 10-second vanilla BF16 control has no recorded full run. Workflow 18 uses optimized full BF16. See [the measured 65-frame vanilla comparisons](BENCHMARKS.md) for a separate workload.

| Workflow | Prompt to MP4 | Sampler | Median step 2–16 | Peak GiB | SSIM vs BF16 | SSIM vs dense INT8 | MAE vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 18 · Full BF16 | 1327.97 s | 1308.05 s | 81.8 s | 179.18 | 1.0000 | 0.8620 | 0.00 |
| 19 · Dense INT8 | 952.83 s | 932.36 s | 58.3 s | 179.91 | 0.8620 | 1.0000 | 7.60 |
| 20 · Spatial 50% | 783.52 s | 762.93 s | 47.7 s | 182.16 | 0.8308 | 0.8237 | 9.17 |
| 21 · Spatial 12.5% | 587.89 s | 567.62 s | 34.6 s | 181.27 | 0.7233 | 0.7225 | 20.36 |
| 28 · Spark 12.5% | 593.11 s | 572.84 s | 35.0 s | 181.04 | 0.8525 | 0.8426 | 8.75 |

At equal density, Spark’s mean luma SSIM changed by +0.1292 against BF16 and +0.1201 against dense INT8. It was closer by SSIM than spatial 12.5% on 121 of 121 frames against BF16 and 121 against dense INT8. MAE changed by -11.61 luma codes against BF16. Lower MAE and higher SSIM indicate greater agreement. Similarity alone cannot rank visual quality.

Mean absolute differences also favored Spark over spatial 12.5% on 121 of 121 action frames against BF16. This is a result for one prompt and seed.

Averages use the first 121 frames, up to 9.68 s, before the earliest contiguous near-black end. The [full scores](results/spark/agreement.json) also include all 125 frames. FFmpeg compares the decoded 8-bit luma at matching presentation timestamps with no spatial alignment or time shift. All [audio and video checks](results/spark/media.json) use the native exports. The stereo stream is 44.1 kHz AAC.

### What the machine did

The timed run used ComfyUI 0.50.0 and PyTorch 2.15.0 on a 256 GiB Apple M5 Ultra. Server startup and interpolation are excluded. The clock starts before the prompt submission and ends at ComfyUI execution success. It includes a fresh text encode, cache fill, first-use kernel work, sampling, decoding and saving. The worker traced completed attention calls without forcing extra synchronizations. Archived runs had different instrumentation. No control render was repeated.

- **149.53 GiB** of packed weights retained, 181.04 GiB peak process footprint sampled about four times per second, 0.000 GiB system swap-out and 1090.2 GB process storage reads. Unified memory makes GPU plus process totals misleading.
- The first step took 43.0 s. Median wait at streamed layer boundaries after it was 0.30 s per step. A separate cache-limited preflight ended after 40 calls at 114 GiB. Normal planning granted the same 150 GiB request as the archive once that worker released memory. No memory guard was bypassed.
- [Every step](results/spark/coverage.json) ran 36 Spark calls and four dense INT8 calls. **576 of 640** used Spark. Each full video query block selected 112 of 896 video blocks plus 1,039 protected rows. Counting individual query–key pairs gives 15.59% inside Spark and 24.03% across all layers. Summary work, planning and the rest of the model are additional costs.

## Identical-input attention checks

The test captured one partial first denoising step of the 896 × 512, 65-frame Canyon setup after rotary embedding. It used the archived prompt features, seed 42, 16-step schedule, dense INT8 and the shared BF16 and FP32 kernels. The captured layers were 2, 7, 13, 19, 25, 31 and 37. Each layer has 30,464 video rows, 224 audio rows and 177 text rows.

| Attention | Time per call | Relative L2 vs dense INT8 | Cosine |
|---|---:|---:|---:|
| Dense INT8 | 207.12 ms | 0.00% | 1.00000 |
| Spatial 12.5% | 47.25 ms | 14.17% | 0.98833 |
| Spark 10% | 40.17 ms | 12.50% | 0.99127 |
| Spark 12.5% | 45.22 ms | 10.94% | 0.99321 |
| Spark 17.5% | 55.71 ms | 8.78% | 0.99549 |
| Spark 20% | 61.49 ms | 7.99% | 0.99622 |
| Spatial 25% | 74.49 ms | 9.69% | 0.99457 |
| Spark 25% | 71.36 ms | 6.76% | 0.99726 |

Each timing is the mean of seven five-call medians, synchronized on Metal, with a warm-up. It includes planning and the protected dispatch. The 20% sample was measured with the additional real-sink checks in a second session. Errors are means of per-layer output norms relative to dense INT8, using identical inputs. They measure a different property from final-image similarity.

Spark 12.5% reduced relative error in 6 of seven layers. Layer 2 moved the other way, from 7.61% spatial to 10.93% Spark. At 17.5% Spark gave 7.45% there. Increasing the video budget is a useful option for early-layer sensitivity. These results cover a single step and prompt.

[Raw layer timings](results/spark/layers.csv) · [QKV provenance](results/spark/tensor-source.json) · [Numerical tests](results/spark/numerical.json) · [Real sink checks](results/spark/real-sinks.json)

## Kernel behavior

1. **Reblock after RoPE.** The [planner](custom_nodes/MAGI2MacSpark/planner.py) samples the time–height–width grid in Hilbert order. All eight queries in each group contribute to the FP32 second moment. A diagonally ordered, regularized rank-64 Cholesky factor projects the keys. A stable balanced binary partition makes full blocks of 64. Each of the eight KV groups gets one new permutation per call. Singular metrics fall back to stable input order.
2. **Select by head.** The [router](custom_nodes/MAGI2MacSpark/route.metal) compares FP32 query and key block means. Deterministic top-k selection breaks ties by block ID. The eight queries sharing a KV order keep separate routes and separate anchor-weighted summaries. Each dropped block contributes its weighted key and value plus an entropy term. Selected blocks are masked out of the summaries.
3. **Keep the learned sink.** The [specialization](custom_nodes/MAGI2MacSpark/shader.py) verifies the existing Metal files before inserting indexing hooks. It gathers into the INT8 packing stage and scatters at output. It reuses the established fused zero-value sink, including the key-centering shift, value mean and probability scale. No zero-logit sink is substituted. For the same sparse logits, the separate formula is `output × sigmoid(LSE − sink)`.
4. **Protect the suffix.** Full audio, text and any partial video queries use the original order and original INT8 key scales. Restoring those scales matters because tile boundaries affect quantization. The protected rows matched dense INT8 byte for byte on all seven captures. Their later model inputs can still change as video features evolve.

Use `python -B test_spark.py` from this folder on the M5 Ultra for the standalone synthetic tests. The diagnostic `attention(..., return_lse=True)` returns unsunk FP32 outputs and natural-log LSE in original row order. The production MPS provider returns corrected BF16 outputs directly. Independent FP32 correction differed from the fused BF16 output by 0.162% in the synthetic test and at most 0.166% on the seven saved layers. The FP32 sparse oracle differed by 0.825% in the synthetic case. An artificial sink logit of +1,000 exercises the original overflow cap and leaves a residual below 10⁻²⁸ on the uniform test.

This is a local Metal adaptation of [Spark-Attn](https://arxiv.org/abs/2611.24256), using the Apple Silicon pack’s H3 planner and the MAGI-2 INT8 tile kernel. It needs no CUDA extension, no MiniMax weights and no changes to global attention routing. The original component notices remain in [the package guide](README.md#source-and-terms).
