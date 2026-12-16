# ComfyUI v0.48.2: regression on the dev instance

December 14, 2026 · M5 Ultra 80 GPU / 256 GiB · macOS 27 · PyTorch 2.15.0 /
torchvision 0.29.2 / **Comfy Kitchen 0.2.43** · comfy-aimdo 0.6.2 · frontend
1.61.16 · templates 0.11.132.

**34 jobs (35 workflow/mode/preprocessor cases) completed twice. Every case
repeats its own bytes, and the 13 stock-reference cases equal stock ComfyUI on
this core. Two cases changed bytes against v0.47.1, both from upstream
changes (Ideogram 4's backbone, BiRefNet's normalization).**

**Timings are flat.** With the GPU idle, 32 of 35 cases read within 1.7% of
v0.47.1 or faster. The three YuE2 cases read 2.0–2.8% slower and H3 1.1–1.7%
slower against the December 2 numbers; run on both cores in one session, YuE2
and H3 are equal ([same-session A/B](#same-session-ab-against-v0471)).

## Tested source and method

- **Core:** `v0.48.2` (`d17e3b67`), 78 commits after `v0.47.1`. The range
  covers v0.47.2 through v0.48.2.
- **Packages:** Kitchen 0.2.42 → 0.2.43, comfy-aimdo 0.6.0 → 0.6.2, templates
  0.11.124 → 0.11.132, embedded docs 0.5.18 → 0.5.19. The frontend was already
  at 1.61.16, newer than the release's pin, and was kept. Torch is unchanged.
- **Pack:** repository `main` at `ee5e048` plus the uncommitted text-generation
  work (weight cache, Qwen3.5 decode kernels) and the repairs below.
- **References:** the [v0.47.1 run](m5-ultra-comfy0471-dec02.md). Fixtures,
  prompts, seeds, steps and inputs are the same.
- **Order:** static review of the core and Kitchen diffs → repairs → full run →
  stock-reference pass → new models → clean re-timing → unpatched pass →
  same-session A/B. The previous environment is kept as `venv-backup-v0471`.
- **Timing conditions:** during the first run on December 14 another
  application held the GPU at 15–20% and the model downloads overlapped the
  first third of the suite. Ten cases that could have been affected (Krea 2,
  Qwen-Image T2I, LTX, H3, YuE2) were timed again that night after the GPU had
  been idle for a minute; the table shows those runs. The other cases are from
  the first run and already matched v0.47.1.

## Repairs

| Route | What changed upstream | Repair |
|---|---|---|
| Flux.3, MOSS-Image | Kitchen 0.2.43: vsa2 and spark attention, LoRA adapter operations, a tilelang backend, 16 gated-delta slots. The eager RoPE and AdaLN sources are byte-identical to 0.2.42 | Admit 0.2.43 in both version lists |
| YuE2 exact RoPE | `llama.py`: KV-cache storage and cast contexts, saved generation state, explicit layer taps reading the raw last layer. Attention, RMSNorm and RoPE are unchanged | Admit the new source hash |
| SeedVR2 VAE fusions | `seedvr/vae.py`: one line. Frame-chunked stages park their waiting pieces in host memory on CUDA only (the fix for the MPS/CPU encode crash) | Admit the new source hash |
| Qwen3.5 decode kernels | Kitchen 0.2.43 raises the gated-delta slot count from 8 to 16; the patch installed for 8 only, so it stood down and Kitchen's stand-in replayed 16 slots per layer | Kernels and PyTorch path take the slot count as a parameter. Byte-identical to the 16-slot stand-in for up to 8 rows per step (ComfyUI's limit); more rows keep the PyTorch path |
| YuE2 ABC stage (pack regression) | None: the general text-generation cache added on December 4 wrapped YuE2's own generation cache, which then saw no hits (5.24 → 5.6 s, 3.4 GiB more) | The general cache defers to YuE2's cache, as it does to Qwen3-VL 4B's |
| Sparse-attention nodes on Mac | New FastPan2 template: `BlockSparseAttention` declines every call on MPS and runs the function ComfyUI hands it, the startup default (sub-quadratic) | The router calls the override with itself as the dense function. A FastPan2 step drops from 26.8 to 14.7 s and equals the graph without the node byte for byte. `ASFP8_OVERRIDE_DENSE=0` restores the stock function |
| Krea 2 cases | None: `Krea2/snofs_krea_v1_3D.safetensors` is no longer in the LoRA folder | The runner runs a case without a LoRA that is missing. `krea2` and `krea2-1024` therefore ran without their LoKr |

Reviewed with no repair needed: `minimax/model.py` (the MLP of a block above
8,192 tokens now runs in two halves; H3 bytes unchanged in all three modes),
`ideogram4/model.py` (rewritten for Ideogram 4.6; the Ideogram route still
engages and equals stock), `samplers.py`, `model_management.py`, `sd.py`,
`modules/attention.py` (spark attention added), `qwen35.py`.

## Results

Warm run, end to end. "Change" is against the v0.47.1 report of December 2.

| Case | Mode | v0.47.1 | v0.48.2 | Change | Repeat bytes | Bytes vs v0.47.1 |
|---|---|---:|---:|---:|---|---|
| sdxl | baseline | 2.50 s | 2.49 s | -0.3% | same | same |
| zimage | baseline | 3.45 s | 3.45 s | -0.1% | same | same |
| krea2 | baseline | 13.84 s | 13.41 s | -3.1% | same | 2 of 4 differ |
| krea2-no-lokr | baseline | 13.48 s | 13.40 s | -0.6% | same | same |
| flux2-t2i | baseline | 2.41 s | 2.44 s | +0.9% | same | same |
| flux2-edit | baseline | 4.94 s | 4.98 s | +0.7% | same | same |
| ideogram4 | baseline | 17.42 s | 17.41 s | -0.1% | same | 4 of 9 differ |
| qwen21-t2i | baseline | 12.55 s | 12.58 s | +0.3% | same | same |
| qwen21-edit | baseline | 23.06 s | 23.20 s | +0.6% | same | same |
| yue2-8s | baseline | 5.24 s | 5.39 s | +2.8% | same | same |
| ltx-diffusion | baseline | 46.04 s | 45.91 s | -0.3% | same | same |
| ltx-conv | baseline | 33.53 s | 33.38 s | -0.5% | same | same |
| h3-exact | baseline | 158.61 s | 160.70 s | +1.3% | same | same |
| h3-attention-smoke | attention_3 | 117.52 s | 119.57 s | +1.7% | same | same |
| h3-attention-smoke | attention_v3 | 138.14 s | 139.66 s | +1.1% | same | same |
| wan-turbo | baseline | 30.54 s | 30.68 s | +0.5% | same | same |
| seedvr-image | baseline | 44.80 s | 44.86 s | +0.1% | same | same |
| krea2-1024 | baseline | 6.04 s | 6.02 s | -0.2% | same | same |
| seedvr-video-120f | baseline | 126.32 s | 125.91 s | -0.3% | same | same |
| yue2-full | baseline | 31.60 s | 32.25 s | +2.0% | same | same |
| yue2-mothersuperior | baseline | 19.89 s | 20.28 s | +2.0% | same | same |
| flux3-distilled-t2i | fast | 5.77 s | 5.79 s | +0.4% | same | same |
| flux3-distilled-edit | fast | 12.71 s | 12.73 s | +0.1% | same | same |
| flux3-base-t2i | fast | 33.04 s | 33.06 s | +0.1% | same | same |
| flux3-base-edit | fast | 75.26 s | 74.75 s | -0.7% | same | same |
| moss-sft-t2i | fast | 18.84 s | 18.86 s | +0.1% | same | same |
| moss-base-t2i | fast | 19.47 s | 19.68 s | +1.1% | same | same |
| preprocess-bg | baseline | 0.74 s | 0.74 s | -0.2% | same | 1 of 1 differ |
| preprocess-pose | baseline | 1.45 s | 1.46 s | +1.1% | same | same |
| preprocess-da3 | baseline | 0.41 s | 0.41 s | +0.1% | same | same |
| preprocess-base | baseline | 0.11 s | 0.12 s | +9.0% | same | same |
| flux3-base-prompt64 | fast | 10.16 s | 8.19 s | -19.4% | same | same |
| moss-sft-1248 | fast | 29.84 s | 30.02 s | +0.6% | same | same |
| fibo2-t2i | baseline | 31.64 s | 31.98 s | +1.1% | same | same |
| fibo2-edit | baseline | 6.86 s | 6.47 s | -5.6% | same | same |

- **Ideogram 4:** 4 of 9 tensors differ from v0.47.1 at the same speed. The
  stock-reference run on this core gives the same bytes as the pack (0 of 9
  differ), so the change is upstream's.
- **preprocess-bg:** BiRefNet's output changed upstream (training
  normalization and resolution, `3b917711`).
- **krea2:** 2 of 4 tensors differ because the LoKr is gone; `krea2-no-lokr`
  reproduces v0.47.1.
- **flux3-base-prompt64:** 10.16 → 8.19 s from the Qwen3.5 decode work.

## Stock-reference pass

13 cases with the fast modules disabled (`ASFP8_DISABLE`), each checked to
have really run without them: SDXL, Z-Image, Flux.2 (2), Ideogram 4,
Qwen-Image 2.1, Krea 2 (2), LTX 2.5 (2), Wan 2.2 Turbo, Fibo 2 (2).
**0 tensors differ in all 13.**

## Unpatched ComfyUI on this core

The same fixtures on ComfyUI v0.48.2 with no custom nodes, run on the night of
December 14–15 with the GPU idle. "Unpatched v0.47.1" is from the
[December 2 report](m5-ultra-comfy0471-dec02.md).

| Workflow | Unpatched v0.47.1 | Unpatched v0.48.2 | Pack | Gain |
|---|---:|---:|---:|---:|
| SDXL 1024² | 2.57 s | 2.56 s | 2.49 s | 1.03× |
| Z-Image Turbo | 7.81 s | 8.12 s | 3.45 s | 2.35× |
| Krea 2 (first case, without its LoKr) | 27.43 s | 30.04 s | 13.41 s | 2.24× |
| Krea 2 | 27.52 s | 29.11 s | 13.40 s | 2.17× |
| Flux.2 Klein T2I | 5.60 s | 5.58 s | 2.44 s | 2.29× |
| Flux.2 Klein edit | 9.22 s | 9.29 s | 4.98 s | 1.87× |
| Ideogram 4 | 43.32 s | 43.25 s | 17.41 s | 2.48× |
| Qwen-Image 2.1 T2I | 28.80 s | 28.93 s | 12.58 s | 2.30× |
| Qwen-Image 2.1 edit | 49.88 s | 50.34 s | 23.20 s | 2.17× |
| YuE2 8 s | 179.60 s | 180.43 s | 5.39 s | 33× |
| LTX 2.5 (diffusion upscale) | 90.64 s | 90.68 s | 45.91 s | 1.98× |
| LTX 2.5 (conv upscale) | 50.99 s | 51.05 s | 33.38 s | 1.53× |
| MiniMax H3 exact | 258.15 s | 274.36 s | 160.70 s | 1.71× |
| Wan 2.2 Turbo | 44.88 s | 46.71 s | 30.68 s | 1.52× |
| SeedVR2 image | 64.94 s | 65.51 s | 44.86 s | 1.46× |
| Krea 2 1024² | 15.36 s | 15.39 s | 6.02 s | 2.56× |
| SeedVR2 video, 120 frames | stopped by the memory guard | stopped by the memory guard (85 GiB at the first step) | 125.91 s | — |
| YuE2 full song | 2319.70 s | 2338.27 s | 32.25 s | 73× |
| YuE2 Mothersuperior | 920.33 s | 926.80 s | 20.28 s | 46× |
| Flux.3 distilled T2I | 12.03 s | 12.10 s | 5.79 s | 2.09× |
| Flux.3 distilled edit | 21.78 s | 21.88 s | 12.73 s | 1.72× |
| Flux.3 base T2I | 69.59 s | 69.14 s | 33.06 s | 2.09× |
| Flux.3 base edit | 118.73 s | 123.52 s | 74.75 s | 1.65× |
| MOSS SFT 1024² | 68.91 s | 69.09 s | 18.86 s | 3.66× |
| MOSS base 1024² | 69.71 s | 70.10 s | 19.68 s | 3.56× |
| BiRefNet, 4 frames | 21.54 s | 20.35 s | 0.74 s | 28× |
| SDPose + detector | 3.13 s | 3.14 s | 1.46 s | 2.15× |
| DA3 Mono Large | 0.46 s | 0.46 s | 0.41 s | 1.12× |
| DA3 Base multi-view | crashes | crashes (Metal matmul dtype assertion) | 0.12 s | — |
| Flux.3 base, prompt expansion | 130.87 s | 136.36 s | 8.19 s | 17× |
| MOSS SFT 1248² + prompt | 92.35 s | 95.34 s | 30.02 s | 3.18× |
| Fibo 2.0 T2I | 87.91 s | 89.17 s | 31.98 s | 2.79× |
| Fibo 2.0 Edit Turbo | 16.19 s | 15.97 s | 6.47 s | 2.47× |

- **H3 is slower unpatched on this core** (258 → 274 s): upstream now runs a
  block's MLP in two halves above 8,192 tokens. The pack replaces that block's
  forward and is not affected.
- **Krea 2** (6–10%) and **Z-Image, Wan 2.2 Turbo, Flux.3 base edit and the
  two prompt-expansion cases** (3–4%) read slower unpatched than on December 2.
  They were not run on both cores in one session, so this is not established
  as a core change.
- **SeedVR2 video and DA3 Base multi-view** fail unpatched as before: the
  first reaches 85 GiB in the Metal driver at the first step and is stopped by
  the harness's memory guard; the second trips a Metal matrix-multiplication
  data-type assertion.

## Same-session A/B against v0.47.1

The cases that read slower than the December 2 report were run with the same
pack on both cores back to back: v0.47.1 from a source export with its own
environment (Kitchen 0.2.42), v0.48.2 from the instance. Warm runs, end to end.

| Case | v0.47.1 | v0.48.2 |
|---|---|---|
| YuE2 full song | 32.48, 32.30, 32.04, 32.40 s | 32.12, 32.43, 32.36, 32.07 s |
| H3 exact, 124 frames | 155.79, 156.60 s | 154.28, 156.47 s |

Both are equal across cores. The December 2 references were taken on a
slightly faster day for YuE2 (31.60 s), and the H3 reading follows how warm the
machine is when the case starts: the same v0.48.2 case gave 160.7 s inside the
suite and 154–156 s here.

The suite's `yue2-8s` number is the second of two runs, which is still warming
(its ABC stage takes 1.56–1.66 s there and 1.49–1.51 s from the third run on).
Three runs with the text-generation cache on and three with it off, twice
each, gave 5.26–5.37 s and 5.20–5.39 s.

## RelayVSR and image-to-3D

These have their own harnesses and are not part of the 35 cases.

| Workflow | Before | v0.48.2 | Bytes |
|---|---:|---:|---|
| RelayVSR x2 | 25.29 s | 25.30 s | latent and frames equal |
| RelayVSR x4 | 92.97 s | 90.31 s | latent and frames equal |
| Pixal3D multi-view | 124.4 s | 124.1 s | 39 of 39 compared outputs equal the reference on this core |
| Pixal3D single view | 75.7 s | 75.0 s | 34 of 34 |
| Trellis 2 single view | 111.2 s | 119.2 s | 32 of 32 |

- **Image-to-3D references were taken again on this core** (277.4 / 177.6 /
  275.6 s): the stock path with only the crash fix and GPU placement enabled.
  The November references no longer apply because BiRefNet's mask changed
  upstream and every later node inherits it. As before, outputs compare through
  the texture VAE decode; `RemeshMesh` and the ambient-occlusion bake are not
  deterministic in ComfyUI itself.
- **Trellis 2 is 7% longer because the object is larger:** with the new mask
  the shape stage has 19,738 tokens where it had 18,420, and that sampler takes
  37.7 s where it took 34.4 s. The other two workflows grow by 1–4% in tokens.
  Single runs, model loading included.

## December 15 recheck

The FastPan2 work on December 15 changed two shared paths: the feed-forward's
second layer (`gelu_tanh` through `linear_input_act`, used by LTX and Wan) and
the Wan VAE channel norm (Wan, Qwen-Image and Krea 2 decode with it). The
cases on those paths were rerun with the new pack and compared with their
December 14 results:

| Case | December 14 | December 15 | Change | Hashed tensors that differ |
|---|---:|---:|---:|---:|
| LTX 2.5 two-stage | 45.91 s | 43.40 s | −5.5% | 0 of 21 |
| LTX 2.5, convolution-heavy | 33.38 s | 29.45 s | −11.8% | 0 of 21 |
| Wan 2.2 Turbo | 30.68 s | 29.98 s | −2.3% | 0 of 19 |
| Qwen-Image 2.1 text-to-image | 12.58 s | 12.59 s | +0.1% | 0 of 4 |
| Qwen-Image 2.1 edit | 23.20 s | 23.12 s | −0.4% | 0 of 5 |
| Krea 2 | 13.41 s | 13.50 s | +0.6% | 0 of 4 |
| Krea 2, 1024² | 6.02 s | 6.05 s | +0.4% | 0 of 4 |
| Ideogram 4 | 17.41 s | 17.43 s | +0.1% | 0 of 9 |

Every case also repeats its own bytes.

The whole suite was then rerun with the final pack of December 15 (the
Ideogram attention tiling included). All 34 cases pass. The 28 cases compared
tensor by tensor equal their previous run on every hashed tensor, SeedVR2 and
the preprocessors equal the v0.47.1 suite as before, and every case repeats its
own bytes. Warm times are within 2.2% of the previous run except the
convolution-heavy LTX case, which read 31.7 s in the sweep (33.4 s in the
December 14 sweep, 29.5 s when run right after short cases: it is the case most
sensitive to how warm the machine is).


## December 16 recheck

Rerun of all 34 cases with the changes of December 16 (text generation from the
quantized weights, Ideogram's shared softmax, the GELU epilogue, the NVFP4
decode, Krea 2 edit and batch fusions). All pass and repeat their bytes, and no
hashed tensor differs from the December 15 run.

| Case | December 15 | December 16 | Change |
|---|---:|---:|---:|
| Ideogram 4 | 17.33 s | 15.59 s | −10.0% |
| Flux.3 base, 64-token prompt | 8.21 s | 7.55 s | −8.1% |
| LTX 2.5 two-stage | 43.63 s | 43.40 s | −0.5% |
| LTX 2.5, convolution-heavy | 31.73 s | 31.21 s | −1.6% |
| Wan 2.2 Turbo | 29.88 s | 29.74 s | −0.5% |

The other cases are within 2% except YuE2, which read 1.7–3.1% slower in the
sweep. With the new features on and off alternately in one session it is level
(5.3–5.5 s either way), so that is the machine, not the pack.

The first pass of this sweep also carried a change to the 3D convolutions
(PyTorch's own op for narrow ones). LTX, Wan and SeedVR2 changed bytes and none
got faster, so it was removed and those five cases were run again; the table has
the second run.


## Pack tests

2,076 passed, 290 skipped on v0.48.2 with every change through December 16.
