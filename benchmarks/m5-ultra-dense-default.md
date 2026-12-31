# INT8 Metal Dense Attention on M5 Ultra

December 30, 2026 · Apple M5 Ultra, 80 GPU cores, 256 GiB · PyTorch 2.15.0 · ComfyUI 0.50.0 + 18 (`cf82f2ac`)

At 2048 × 2048, the new setting saved **26.44 seconds on MOSS**, **11.77 seconds on Ideogram** and **3.81 seconds on Krea** during sampling. The same seed produced visibly different details in all three images. Keep the setting off for matching a prior result. For a new high-resolution job, try it on and check any lettering at full size.

[Preference and model controls](../docs/int8-attention.md) · [Per-step times, dispatch shapes and hashes](data/m5-ultra-dense-default.json) · [Example workflows](../integrations/m5_comfy050/README.md)

## Three decoded image comparisons

| Model | Input size | Steps | Off | On | Time saved | INT8 calls |
|---|---|---:|---:|---:|---:|---:|
| Krea 2 Turbo | 2048 × 2048 | 8 | 31.90 s | 28.09 s | 11.9% | 28 in one step |
| MOSS Image SFT | 2048 × 2048 | 25 | 132.17 s | 105.73 s | 20.0% | 84 in one step |
| Ideogram 4 Turbo | 2048 × 2048 | 12 | 103.90 s | 92.13 s | 11.3% | 816 |

Both sides used the **same optimized Apple Silicon installation**, the same submitted graph and the same INT8 ConvRot weights. The only change was `AppleSilicon.Attention.DenseINT8`. Off measures the existing optimized Apple path. Earlier [stock ComfyUI results](m5-ultra-comfy050-models-dec29.md) address a different question.

- **Krea 2 Turbo** kept the central bottle. Its invented label lettering and flower arrangement changed. This path uses 48 query heads and 12 KV heads without replicating KV tensors.
- **MOSS Image SFT** retained the MOSS marquee. Compare the coat, the people at the right edge and the spread of reflections on the pavement. The two branches had 16,407 and 16,467 tokens.
- **Ideogram 4 Turbo** kept the requested poster text, including BOTANIC STUDY and FIELD NOTES · 04. Flowers, stems and pear shading changed. Both diffusion models received the setting. The counter recorded 816 calls with 18 heads of width 256.

The Krea and MOSS runs predated the final dispatch counter. Their counts come from separate first-step checks using the same inputs and resolution. For every other row, the counter wrapped the live kernel during the timed run. Calls refer to attention invocations, independent of the number of heads.

## Additional sampler checks

| Model | Input size | Steps | Off | On | Time saved | INT8 calls |
|---|---|---:|---:|---:|---:|---:|
| LTX-2.5 22B distilled | 1920 × 1088 × 121 | 3 | 46.52 s | 39.38 s | 15.4% | 144 |
| LTX-2.5 22B distilled | 1280 × 704 × 97 | 2 | 7.38 s | 6.98 s | 5.5% | 96 |
| Wan 2.2 I2V 14B | 512 × 512 × 81 | 4 | 27.42 s | 23.47 s | 14.4% | 160 |
| MiniMax H3 | 864 × 480 × 124 | 2 | 13.36 s | 11.91 s | 10.9% | 100 |
| FLUX.2 Klein 9B | 2048 × 2048 | 4 | 12.13 s | 10.58 s | 12.8% | 128 |
| FLUX.3 Klein distilled | 2048 × 2048 | 3 | 6.70 s | 5.61 s | 16.3% | 99 |
| Qwen Image 2.1 | 1536 × 1536 | 3 | 3.88 s | 3.47 s | 10.7% | 96 |
| Fibo 2 Dev | 1536 × 1536 | 3 | 8.52 s | 7.74 s | 9.1% | 138 |
| Z-Image Turbo | 2048 × 2048 | 3 | 7.26 s | 6.41 s | 11.7% | 96 |
| SDXL | 2048 × 2048 | 4 | 3.18 s | 3.00 s | 5.5% | 40 |

Video dimensions include the number of frames. All output tensors were finite. These tests ended at the latents, so they establish kernel coverage and sampling cost only. Neither motion quality nor audio was evaluated.

- LTX-2.5 sampled the audio and video streams together. Only the long video self-attention calls qualified. At 11,440 video tokens the saving was 5.5%. At 32,640 it was 15.4%. The larger check used the first three sigma intervals at the stated size, with INT8 first. It did not include a separate upscale stage.
- Wan 2.2 includes both high- and low-noise sampler loops with LightX2V adapters. These timings do not apply directly to the Wan 2.1 ID-V2V example.
- MiniMax H3 used ordinary text-to-video sampling with audio, with no separate H3 attention recipe. All 50 blocks in both calls reached INT8. A dedicated H3 recipe can protect the prefix or limit the affected steps and layers. The global mode can quantize the full eligible call.
- SDXL used 64-channel heads. Only the 16,384-token calls qualified. Excluding the first interval reduced the observed saving to **2.2%**. Treat small differences as provisional.

## Method and cutoffs

One matched pair per row. The observer synchronized Metal at the start and end of `KSAMPLER.sample` and after each step callback. This excludes weight loading, conditioning, VAE decode and export. The first interval can include kernel setup. The second run may reuse cached work. The JSON reports execution order, all intervals, and each median after excluding the first callback per sampler. Both orders were represented across the suite. This is a measurement on one Mac and one seed per case.

The policy uses the shorter of the query and key lengths. The defaults follow warmed kernel measurements, including model-specific paths.

| Head width or path | Default minimum | Evidence |
|---|---:|---|
| 128 | 4,096 | With 24 heads in BF16, 2.25 ms → 1.99 ms at 4,096. Grouped Krea at 4,121 measured 3.96 ms → 3.39 ms. |
| 256 | 4,096 | Ideogram’s optimized Apple kernel took 5.27 ms at 4,414, compared with 4.78 ms for INT8. |
| 64 | 8,192 | SDXL-shaped BF16 ran slower with INT8 at 4,096. At 8,192 it took 2.94 ms against 3.26 ms. |
| MOSS tile32 | 5,632 | At 4,119 the optimized Apple path took 1.92 ms against 2.12 ms. At 6,167, INT8 took 3.88 ms against 4.19 ms. |

The installed MOSS guard preserved identical one-step output bytes at 1024 × 1024 with either preference. At 1248 × 1248 all 84 eligible calls used INT8. Eight direct FP16 and BF16 checks matched the previous INT8 kernel, repeated-KV reference or pre-extension wide-head shader byte for byte. These comparisons check continuity of the INT8 implementation. Switching from standard attention to INT8 still changes arithmetic.

The setting starts off. Open **Settings → Apple Silicon → Attention → INT8 Metal Dense Attention**. Use **Attention Backend (Apple Silicon)** with `standard_apple` for one model that should opt out, or `dense_metal_auto` for a single-model opt-in.
