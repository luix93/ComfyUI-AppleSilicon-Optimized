# Model speed after the ComfyUI update

December 29, 2026 · M5 Ultra · 80 GPU cores · 256 GiB · macOS 27

**The median warm time across 35 cases was 2.1% longer than on v0.49.1.**
The first pass put 32 cases within 5% of the earlier time or faster. Two
of the three larger differences were FLUX.2. Both were within 3% when
compared in the same session.

## Follow-up timings

- **MOSS SFT, 1248 × 832, 25 steps.** The previous pack took 31.27 s on
  the new core with its fast path off. The compatibility fix brought that to
  17.63 and 17.69 s warm. The v0.49.1 result was 17.52 s. All eight hashes
  matched. This is a separate workflow from the square cases below.
- **FLUX.2 Klein.** Old, updated, updated, old with five warm samples per
  visit produced ten samples per version and task. The medians were 2.402 → 2.464 s for generation and
  5.086 → 5.052 s for editing. All compared output hashes matched.
- **MiniMax H3.** In the full 124-frame runs, exact took 4.2% longer,
  Dense Metal took 4.1% longer and SOL Metal fast took 7.2% longer.
  SOL sampling itself went from 107.5 to 115.8 s. The sparse route
  remained active and all nine hashes matched its previous result.
  A short same-session check kept the same resolution, 124 frames, seed
  and SOL preset and used eight sampling steps. Sampling took 43.08 s
  on the archived build and 44.19 s on the update (+2.6%).
  9 of 9 hashes matched between the two runs. This check excludes model
  loading and video decoding. It does not replace the 20-step measurement.

## Warm time by workflow

Each time is a complete second run of the recurring benchmark, in seconds.
The right column compares hashes against the earlier workflow on the same
attention preset. Cold loads, shader compilation and model switching can
make the first run substantially longer.

| Workflow | v0.49.1 | Updated | Time change | Hashes matched |
| --- | ---: | ---: | ---: | ---: |
| SDXL | 2.49 | 2.54 | +2.3% | 5/5 |
| Z-Image Turbo | 3.43 | 3.45 | +0.6% | 5/5 |
| Krea 2, original graph | 13.41 | 13.56 | +1.1% | 4/4 |
| Krea 2, no adapter | 13.36 | 13.47 | +0.8% | 4/4 |
| FLUX.2 Klein, text to image | 2.40 | 2.71 | +12.8% | 9/9 |
| FLUX.2 Klein, edit | 4.90 | 5.46 | +11.4% | 11/11 |
| Ideogram 4 | 15.41 | 15.80 | +2.6% | 9/9 |
| Qwen-Image 2.1, text to image | 12.46 | 12.80 | +2.7% | 4/4 |
| Qwen-Image 2.1, edit | 22.80 | 23.50 | +3.1% | 5/5 |
| YuE2, 8 s [1] | 5.42 | 5.45 | +0.5% | 3/3 |
| LTX 2.5, diffusion upscale | 42.99 | 44.10 | +2.6% | 21/21 |
| LTX 2.5, convolution upscale | 31.43 | 29.74 | -5.4% | 21/21 |
| MiniMax H3, exact | 158.05 | 164.73 | +4.2% | 9/9 |
| MiniMax H3, SOL Metal fast | 119.67 | 128.29 | +7.2% | 9/9 |
| MiniMax H3, Dense Metal balanced | 139.26 | 144.92 | +4.1% | 9/9 |
| Wan 2.2 Turbo | 29.30 | 30.35 | +3.6% | 19/19 |
| SeedVR2, 7200 × 4800 RGBA | 44.51 | 45.46 | +2.1% | 0/3 |
| Krea 2, 1024² | 5.92 | 6.16 | +4.0% | 4/4 |
| SeedVR2, 120 frames | 126.30 | 129.78 | +2.8% | 0/3 |
| YuE2, full [1] | 64.11 | 64.34 | +0.4% | 3/3 |
| YuE2, piano | 21.54 | 21.10 | -2.0% | 3/3 |
| FLUX.3 distilled, text to image | 5.76 | 5.85 | +1.7% | 6/6 |
| FLUX.3 distilled, edit | 12.64 | 13.00 | +2.8% | 3/8 |
| FLUX.3 base, text to image | 32.82 | 33.58 | +2.3% | 6/6 |
| FLUX.3 base, edit | 76.08 | 76.87 | +1.0% | 3/8 |
| MOSS SFT, 1024² | 18.63 | 19.03 | +2.1% | 8/8 |
| MOSS base, 1024² | 19.29 | 20.18 | +4.6% | 8/8 |
| BiRefNet | 0.712 | 0.738 | +3.8% | 1/1 |
| SDPose and detector | 1.45 | 1.48 | +1.6% | 1/1 |
| Depth Anything 3 Mono Large | 0.411 | 0.380 | -7.5% | 0/1 |
| Depth Anything 3 Base, multi-view | 0.112 | 0.090 | -19.4% | 0/1 |
| FLUX.3 base, prompt expansion | 7.11 | 7.06 | -0.6% | 3/8 |
| MOSS SFT, 1248² with prompt expansion | 29.51 | 30.09 | +1.9% | 8/8 |
| Fibo 2.0, text to image | 31.39 | 32.02 | +2.0% | 8/8 |
| Fibo 2.0 Edit Turbo | 6.54 | 6.39 | -2.3% | 10/10 |

[1] The two YuE2 benchmarks with a film-specific prompt used a new original
instrumental prompt on both versions. Their baselines were measured again
on v0.49.1. Both historical Krea 2 cases run without the unavailable adapter.

## What was measured

The main core moved from `0df3a9ad` to `cf82f2ac`, 18 commits past
[v0.50.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.50.0).
PyTorch stayed at 2.15.0 and torchvision at 0.29.2. Kitchen is 0.2.45,
frontend 1.62.4 and Manager 4.7. The earlier reference used Kitchen
0.2.44. The initial workflow pass ran while compatibility changes were
being tested. The affected routes received separate follow-up checks.

All 35 cases repeated their warm hashes. Of 245 comparisons, 222 matched
v0.49.1 directly. The other 23 are confined to the three FLUX.3 edits,
two SeedVR2 cases and two depth maps. [The core changed Lanczos
resizing](https://github.com/Comfy-Org/ComfyUI/commit/3640a9fa). Setting
`ASFP8_LANCZOS=pillow` restored all seven cases and reproduced all five
archived PNG/MP4 files byte for byte. The default retains the updated
colors. The opaque-alpha repair kept all 103,680,000 RGB bytes in the
7200 × 4800 SeedVR2 export and took 45.38 s on the separate warm retest.

The benchmark keeps the earlier launch flags, including
`--use-pytorch-cross-attention` where the fixture requests it. On a
separate live server with all installed nodes, five production queue
runs matched the benchmark pixels with that flag. Under Desktop defaults
the VAE uses split attention. The old and new default launches matched for
Z-Image, FLUX.2 Edit, the MOSS issue workflow and Prompt Studio. The FLUX.3
edit matched with the old resize. No change was made to the Desktop flags.

The 13 text-generation configurations also reproduced both 200-token
outputs per configuration against the conversion control. The wider
Qwen decoding check compared 366 transitions including 16-row calls, with
no state or output mismatches. These checks cover decoding and generated
text separately from end-to-end rendering speed.
