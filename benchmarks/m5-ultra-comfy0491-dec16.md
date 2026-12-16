# ComfyUI v0.49.1: regression and new models on the dev instance

December 16, 2026 · M5 Ultra 80 GPU / 256 GiB · macOS 27 · PyTorch 2.15.0 /
torchvision 0.29.2 / **Comfy Kitchen 0.2.44** · frontend 1.61.21 · templates
0.11.136.

**34 jobs (35 workflow/mode/preprocessor cases) completed twice. Every case repeats
its own bytes, every hashed output equals the v0.48.2 run, and the 13
stock-reference cases equal stock ComfyUI on this core.** Timings are level with
v0.48.2 or slightly better.

New in this core: **ACE Music v1 Flash** writes a one-minute song in 20 s,
**Direct3D-V3-1.1** refines a mesh in 122 s, and **SenseNova-Realita** runs on the
MiniMax H3 route.

## Tested source and method

- **Core:** `v0.49.1` (`0df3a9ad`), from `v0.48.2`. Torch is unchanged.
- **Packages:** Kitchen 0.2.43 → 0.2.44, templates 0.11.132 → 0.11.136, embedded
  docs 0.5.19 → 0.5.20, frontend 1.61.16 → 1.61.21. The previous environment is kept
  as `venv-backup-v0482`.
- **Pack:** repository `main` at `ee5e048` plus the uncommitted work of
  December 14–16.
- **References:** the [v0.48.2 run](m5-ultra-comfy0482-dec14.md) in its final state of
  December 16. Fixtures, prompts, seeds, steps and inputs are the same.
- **Order:** static review of the core and Kitchen diffs → repairs → full run with
  the GPU idle → stock-reference pass → new models → recheck of eight cases with the
  final pack → unpatched pass.

## Repairs

| Route | What changed upstream | Repair |
|---|---|---|
| Every route with its own attention call | New **Seamless Tiling** node. ComfyUI applies it in its attention wrapper, which the pack's router replaces, so the option would have been ignored | The router applies the same core function with itself as the attention. Krea 2, MOSS and the opt-in H3 kernels hand such calls to it. A test compares it with ComfyUI's own path |
| MOSS-Image | `moss_image/model.py`: tiling layout. `ops.py`: a quantized weight whose dtype differs from the input goes straight to the module's forward, which this route did already | Admit both source hashes |
| Flux.3, MOSS-Image | Kitchen 0.2.44: CUDA kernels for Turing, HIP priorities. The eager backend is byte-identical to 0.2.43 | Admit 0.2.44 in both version lists |
| Qwen3.5 text generation | Not new: ComfyUI reuses the host memory of a step's control vector after two steps and waits for the copy on CUDA only. ACE Music Flash is the first model that reads tokens back less often, and its songs changed from run to run | The copy gets a source nobody overwrites |

Reviewed with no repair needed: `krea2/model.py`, `qwen_image21/model.py`,
`lightricks/av_model.py` and `model.py` (CUDA allocation graphs around unchanged
arithmetic), `ideogram4/model.py`, `flux/model.py`, `flux3/model.py`,
`lumina/model.py`, `minimax/model.py`, `sd.py`, `samplers.py`,
`k_diffusion/sampling.py` (earlier release of temporaries), `qwen35.py`.

## Results

Warm run, end to end.

| Case | Mode | v0.48.2 | v0.49.1 | Change | Repeat bytes | Bytes vs v0.48.2 |
|---|---|---:|---:|---:|---|---|
| sdxl | baseline | 2.53 s | 2.46 s | −2.8% | same | same |
| zimage | baseline | 3.45 s | 3.39 s | −1.7% | same | same |
| krea2 | baseline | 13.42 s | 13.27 s | −1.1% | same | same |
| krea2-no-lokr | baseline | 13.39 s | 13.17 s | −1.6% | same | same |
| flux2-t2i | baseline | 2.42 s | 2.41 s | −0.6% | same | same |
| flux2-edit | baseline | 5.05 s | 4.88 s | −3.4% | same | same |
| ideogram4 | baseline | 15.59 s | 15.45 s | −0.9% | same | same |
| qwen21-t2i | baseline | 12.64 s | 12.56 s | −0.6% | same | same |
| qwen21-edit | baseline | 23.13 s | 22.89 s | −1.1% | same | same |
| yue2-8s | baseline | 5.51 s | 5.55 s | +0.7% | same | same |
| ltx-diffusion | baseline | 43.40 s | 43.15 s | −0.6% | same | same |
| ltx-conv | baseline | 31.21 s | 30.94 s | −0.9% | same | same |
| h3-exact | baseline | 162.56 s | 154.29 s | −5.1% | same | same |
| h3-attention-smoke | attention_3 | 120.03 s | 117.30 s | −2.3% | same | same |
| h3-attention-smoke | attention_v3 | 140.76 s | 137.79 s | −2.1% | same | same |
| wan-turbo | baseline | 29.74 s | 29.32 s | −1.4% | same | same |
| seedvr-image | baseline | 44.91 s | 44.76 s | −0.3% | same | same |
| krea2-1024 | baseline | 6.06 s | 5.97 s | −1.4% | same | same |
| seedvr-video-120f | baseline | 126.64 s | 124.91 s | −1.4% | same | same |
| yue2-full | baseline | 33.01 s | 33.30 s | +0.9% | same | same |
| yue2-mothersuperior | baseline | 21.02 s | 20.90 s | −0.6% | same | same |
| flux3-distilled-t2i | fast | 5.79 s | 5.78 s | −0.1% | same | same |
| flux3-distilled-edit | fast | 12.75 s | 12.63 s | −0.9% | same | same |
| flux3-base-t2i | fast | 33.05 s | 32.97 s | −0.2% | same | same |
| flux3-base-edit | fast | 75.47 s | 75.06 s | −0.5% | same | same |
| moss-sft-t2i | fast | 18.96 s | 18.72 s | −1.2% | same | same |
| moss-base-t2i | fast | 19.63 s | 19.33 s | −1.5% | same | same |
| preprocess-bg | baseline | 0.71 s | 0.71 s | −0.5% | same | same |
| preprocess-pose | baseline | 1.45 s | 1.45 s | +0.6% | same | same |
| preprocess-da3 | baseline | 0.41 s | 0.41 s | +0.6% | same | same |
| preprocess-base | baseline | 0.11 s | 0.12 s | +7.3% | same | same |
| flux3-base-prompt64 | fast | 7.55 s | 6.94 s | −8.0% | same | same |
| moss-sft-1248 | fast | 29.89 s | 29.60 s | −1.0% | same | same |
| fibo2-t2i | baseline | 31.62 s | 31.36 s | −0.8% | same | same |
| fibo2-edit | baseline | 6.43 s | 6.50 s | +1.1% | same | same |

H3 exact reads 5% faster than its v0.48.2 number; that case follows how warm the
machine is when it starts (154–163 s across runs of v0.48.2).

## Stock-reference pass

13 cases with the fast modules disabled (`ASFP8_DISABLE`), each checked to have
really run without them: SDXL, Z-Image, Flux.2 (2), Ideogram 4, Qwen-Image 2.1,
Krea 2 (2), LTX 2.5 (2), Wan 2.2 Turbo, Fibo 2 (2). **0 tensors differ in all 13.**

## Recheck with the final pack

The new models touched code that other workflows share (Qwen3.5 prompt processing,
direct weight reading, the attention builder). Eight cases were run again:

| Case | Before | After | Hashed tensors that differ |
|---|---:|---:|---:|
| Flux.3 distilled T2I | 5.78 s | 5.78 s | 0 of 6 |
| Flux.3 distilled edit | 12.68 s | 12.63 s | 0 of 8 |
| Flux.3 base, 64-token prompt | 7.16 s | 6.94 s | 0 of 8 |
| MOSS SFT 1024² | 18.76 s | 18.72 s | 0 of 8 |
| YuE2 8 s | 5.50 s | 5.55 s | 0 of 3 |
| Qwen-Image 2.1 T2I | 12.59 s | 12.56 s | 0 of 4 |
| Wan 2.2 Turbo | 29.43 s | 29.32 s | 0 of 19 |
| Ideogram 4 | 15.49 s | 15.45 s | 0 of 9 |

Seven prompt encoders were also rerun against the December 16 token ids: identical
on all of them, with Qwen3.5-9B INT8 41.4–44.2 → 45.5–48.1 tok/s at three drafts and
28.6–32.6 → 28.9–34.3 without drafts.

## New models

All INT8 ConvRot checkpoints from Comfy-Org, template settings, warm runs unless noted.

### ACE Music v1 Flash, 60 s song

| Stage | December 15 pack | This pack |
|---|---:|---:|
| Plan and ABC score | 11.2 s | 7.3–8.5 s |
| Music tokens (1,500) | 165.3 s | 9.0–9.5 s |
| Sampling, 15 steps `ab3` | 4.0–4.2 s | 2.2–2.3 s |
| Audio decode | 2.2–3.9 s | 1.5–1.6 s |
| Whole workflow, checkpoint loaded | 184.6 s | **20.1 s** |

- **Exactness:** every node's output equals a run on ComfyUI's own per-token step, its
  own delta-rule loops and converted weights. 300 to 900 tokens of each stage were
  also compared token by token in four modes.
- **The December 15 column is not a byte reference.** Its songs depended on timing
  (see Repairs), so the tokens differ from today's. The reference run has the fix and
  none of the new kernels; it takes 37.4 s.
- **INT8 in the music model:** the pack's W8A8 kernel gives 2.2 s against 3.6 s with
  ComfyUI's converted weights on MPS. The final latent differs by 1.2% (relative L2;
  correlation 0.9999). W8A8 is what the checkpoint runs on CUDA.
- **Memory:** 12.2 GiB peak.

### Direct3D-V3 and Direct3D-V3-1.1

Three stages (512, 1024, 1536) on the Viking axe mesh, background removal included.

| | ComfyUI's operations on the GPU | Before | This pack |
|---|---:|---:|---:|
| v1.1 (BF16) | 208.3 s | 143.7 s | **121.7 s** |
| v1.0 (FP16) | 173.5 s | 105.9 s | **99.9 s** |

All 13 node outputs equal the reference for both versions.

### SenseNova-Realita V1.0

A MiniMax H3 finetune with the same tensors. 864 × 480, 124 frames, H3's image and
text models.

| Steps | Sampling | Whole workflow |
|---|---:|---:|
| 20 (H3's template) | 138.4 s (6.5 s per step) | 170.6 s, models loading |
| 4 (the model's own setting) | 25.7 s | **37.3 s** |

It runs H3's exact route at H3's speed. The output was checked by eye only, not
against the model's own runtime. ComfyUI generates the whole clip at once; the
model's chunked streaming, reference audio and per-chunk prompts have no nodes yet.

## Unpatched ComfyUI on this core

The same fixtures on ComfyUI v0.49.1 with no custom nodes, run on December 16 with the
GPU idle. "Unpatched v0.48.2" is from the
[December 14 report](m5-ultra-comfy0482-dec14.md#unpatched-comfyui-on-this-core).

| Workflow | Unpatched v0.48.2 | Unpatched v0.49.1 | Pack | Gain |
|---|---:|---:|---:|---:|
| SDXL 1024² | 2.56 s | 2.54 s | 2.46 s | 1.03× |
| Z-Image Turbo | 8.12 s | 8.27 s | 3.39 s | 2.44× |
| Krea 2 (first case, without its LoKr) | 30.04 s | 29.56 s | 13.27 s | 2.23× |
| Krea 2 | 29.11 s | 27.94 s | 13.17 s | 2.12× |
| Flux.2 Klein T2I | 5.58 s | 5.61 s | 2.41 s | 2.33× |
| Flux.2 Klein edit | 9.29 s | 9.20 s | 4.88 s | 1.89× |
| Ideogram 4 | 43.25 s | 43.07 s | 15.45 s | 2.79× |
| Qwen-Image 2.1 T2I | 28.93 s | 28.76 s | 12.56 s | 2.29× |
| Qwen-Image 2.1 edit | 50.34 s | 49.81 s | 22.89 s | 2.18× |
| YuE2 8 s | 180.43 s | 123.88 s | 5.55 s | 22× |
| LTX 2.5 (diffusion upscale) | 90.68 s | 90.03 s | 43.15 s | 2.09× |
| LTX 2.5 (conv upscale) | 51.05 s | 50.44 s | 30.94 s | 1.63× |
| MiniMax H3 exact | 274.36 s | 271.29 s | 154.29 s | 1.76× |
| Wan 2.2 Turbo | 46.71 s | 44.46 s | 29.32 s | 1.52× |
| SeedVR2 image | 65.51 s | 64.89 s | 44.76 s | 1.45× |
| Krea 2 1024² | 15.39 s | 15.35 s | 5.97 s | 2.57× |
| SeedVR2 video, 120 frames | stopped by the memory guard | stopped by the memory guard (85 GiB at the first step) | 124.91 s | — |
| YuE2 full song | 2338.27 s | 1575.63 s | 33.30 s | 47× |
| YuE2 Mothersuperior | 926.80 s | 631.35 s | 20.90 s | 30× |
| Flux.3 distilled T2I | 12.10 s | 12.01 s | 5.78 s | 2.08× |
| Flux.3 distilled edit | 21.88 s | 21.75 s | 12.63 s | 1.72× |
| Flux.3 base T2I | 69.14 s | 68.66 s | 32.97 s | 2.08× |
| Flux.3 base edit | 123.52 s | 122.78 s | 75.06 s | 1.64× |
| MOSS SFT 1024² | 69.09 s | 68.66 s | 18.72 s | 3.67× |
| MOSS base 1024² | 70.10 s | 69.75 s | 19.33 s | 3.61× |
| BiRefNet, 4 frames | 20.35 s | 21.92 s | 0.71 s | 31× |
| SDPose + detector | 3.14 s | 3.04 s | 1.45 s | 2.10× |
| DA3 Mono Large | 0.46 s | 0.46 s | 0.41 s | 1.12× |
| DA3 Base multi-view | crashes | crashes (Metal matmul dtype assertion) | 0.12 s | — |
| Flux.3 base, prompt expansion | 136.36 s | 136.03 s | 6.94 s | 20× |
| MOSS SFT 1248² + prompt | 95.34 s | 94.50 s | 29.60 s | 3.19× |
| Fibo 2.0 T2I | 89.17 s | 87.91 s | 31.36 s | 2.80× |
| Fibo 2.0 Edit Turbo | 15.97 s | 15.93 s | 6.50 s | 2.45× |

- **YuE2 takes about a third less time unpatched on this core.** The likely reason is
  upstream change 18415 (`6fe8a346`): a quantized layer fused with its activation no
  longer dequantizes its weight twice. This was not isolated in a separate run. The
  pack's own YuE2 time is unchanged.
- **SeedVR2 video and DA3 Base multi-view** still fail unpatched, for the same reasons as
  on v0.48.2.

### New models

First run of each, models loading included, so the pack's times are higher than the warm
ones above.

| Workflow | Unpatched | Pack | Gain |
|---|---:|---:|---:|
| ACE Music Flash, 10 s song | 1,623 s | 23.7 s | 68× |
| Direct3D-V3-1.1 | 324.3 s | 124.5 s | 2.6× |
| SenseNova-Realita, 4 steps | 107.5 s | 46.3 s (sum of its nodes) | 2.3× |

- **ACE:** unpatched ComfyUI runs the language model on the CPU, at 1.6 tok/s for the
  score and 1.4 tok/s for the music. The score is sampled on another device there, so
  its length differs (2,356 tokens against the pack's 2,259) and the songs are not the
  same. Only a 10-second song was run unpatched.
- **Direct3D-V3-1.1 peak memory:** 43 GiB unpatched, 19–20 GiB with the pack. Its two
  pack runs took 124.5 and 124.2 s here, against 121.7 s in the earlier warm run.

### ACE Music Flash by song length

Final pack, every run with another seed. The score's length depends on the seed.

| Song | Runs | Score tokens | Peak memory |
|---|---:|---:|---:|
| 60 s | 23.1 s with loading, then 19.9 and 21.7 s | 987–1,249 | 12.1 GiB |
| 180 s | 57.2 s with loading, then 54.4 s | 2,532–2,688 | 13.2 GiB |

## Pack tests

2,118 passed, 290 skipped on v0.49.1.
