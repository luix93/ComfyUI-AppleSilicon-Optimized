# Release notes

## December 4, 2026 — MiniMax-H3-Image

- **MiniMax-H3-Image (new in v0.47.1):** every H3 route engages on the image
  model. A 16 MP image (5024×3360, 6 steps, 16,768 tokens) takes **47.6 s
  against 116.0 s unpatched (2.44×)**, warm, on M5 Ultra.
- **Exact attention schedule from 8,192 tokens:** the long-clip schedule of the
  exact H3 attention kernel (`ASFP8_H3_LONG_ATTN`) applied only above 30,000
  tokens. It is faster from 8,192 (1–5% per call) with the same bytes at every
  length, so it now starts there. The 16 MP image samples about 4% faster
  (45.4 → 43.6 s in a same-session A/B) with identical latents and pixels.
  Mid-length H3 video clips take the same schedule.
- **Dense Metal fix:** the tiled INT8 attention kernel (`dense_metal`, the
  Dense Metal presets) returned NaN rows when the key count was a multiple of
  64 and a row's last key tile scored far below zero. The INT8 output
  projection then turned those rows into finite garbage: patchy, smeared
  regions instead of a failed image. Fixed; a 16 MP H3 Image run now has no
  non-finite value in any of its 300 attention calls.
- **Large text encoders stay on the CPU on smaller Macs:** the pack moved
  every text encoder to the GPU. ComfyUI keeps a CPU encoder as memory-mapped
  file pages, which macOS drops under pressure without swapping; on the GPU the
  same weights are ordinary process memory. With H3 Image's 25 GiB encoder that
  put a 4 MP image at **49.6 GiB** against 35.0 GiB unpatched, so a 48 GB Mac
  swapped. An encoder above max(16 GiB, 30% of RAM) now keeps ComfyUI's
  placement: **26.4 GiB at 4 MP and 28.4 GiB at 16 MP** (unpatched: 35.0 and
  50.1 GiB), with sampling time unchanged. Text encoding for that encoder runs
  at CPU speed (8.2 s against 2.3 s on M5 Ultra), and its conditioning equals
  unpatched ComfyUI's. `ASFP8_TE_MPS_MAX_GB` sets the limit; `0` removes it.
- **Qwen-Image 2.1 at 2 MP and above:** text-to-image attention (target queries
  against the cached prefix plus target) now uses the exact query-cache kernel
  from 8,192 queries. A 4 MP image samples **17.7 → 16.3 s** with identical
  latents.
- **Krea 2 at 4 MP:** the exact paired MLP kernel stopped at 14,336 tokens; it
  now covers 17,408 (4 MP plus the text tokens). **32.2 → 31.2 s** sampling,
  identical latents.
- **4 MP scaling check:** no route fails at 4 MP. Against unpatched ComfyUI the
  pack is 2.5× (Krea 2 Turbo) and 2.2× (Qwen-Image 2.1) faster there, down from
  2.9× and 2.8× at 1 MP, because attention grows from about a sixth of a step
  to nearly half and its exact kernel has less headroom than the INT8 linear
  layers. Unpatched ComfyUI cannot decode Krea 2 at 4 MP (Metal tensor-size
  error); the pack decodes it in 0.6 s.

## December 2, 2026 — ComfyUI v0.47.1 support

- **Regression:** 35 cases on v0.47.1 (`95dbea1f`, 150 commits after
  `fca60fe7`) with PyTorch 2.15.0, Kitchen 0.2.42 and frontend 1.59.15. Every
  case repeats its bytes, the core changes no tested output, and 13
  stock-reference cases equal stock on this core.
  [Report](benchmarks/m5-ultra-comfy0471-dec02.md).
- **Unpatched comparison:** the same suite on v0.47.1 without the pack, same
  session. The pack is faster in every workflow and timed stage (image models
  2.1–3.7×, video 1.5–2.0×, YuE2 34–73×; SDXL 1.03×).
  [Table](benchmarks/m5-ultra-comfy0471-dec02.md#unpatched-comfyui-on-this-core).
- **Flux.3 / MOSS:** admit Kitchen 0.2.42 (CUDA/HIP kernel work, `sol_attn` key
  lengths, HIP-only tiled INT8 weights; eager RoPE and AdaLN byte-identical).
  MOSS also admits the new `ops.py` (VBAR pin tracking, w3/w5 formats).
  Flux.3 Base T2I 43.44 → 33.04 s; MOSS SFT 34.08 → 18.84 s.
- **YuE2:** admit the new `llama.py` (generation changes only). Full song
  38.52 → 31.60 s.
- **Flux fast path:** calls that stock builds in token chunks
  (`transformer_options["chunk_tokens"]`, UltraTex multi-view) fall back to
  stock's block forward.
- **Tests:** the mesh-bake any-hit test follows the core's scalar `tmax`; new
  Flux token-chunking fallback test.

## November 13, 2026 — Pixal3D / Trellis 2 image-to-3D on MPS

Multi-view crashed in stock and now takes 118.5 s. Single-view Pixal3D:
172.7 → 72.1 s. Single-view Trellis 2: 299.3 → 118.1 s. Stock bytes on every
deterministic node. [Report](benchmarks/m5-ultra-pixal3d-nov13.md).

- **Pixal3D multi-view now runs:** stock ComfyUI crashed in
  `Trellis2TextureStage` on MPS (`int32_t` overflow in `grid_sample`: a
  stepped view slice left a 2³²-element stride). New `trellis2_mps` re-views
  the tensor, with no copy and the same bytes.
- **`bincount_mps` (new, all models):** unweighted `torch.bincount` on MPS
  tensors runs on the CPU. MPS takes about 4.4 µs per element (27 s for 6.3 M
  voxels). Shape VAE decode 55–125 s → 4.2–8.0 s, remesh about halved. Counts
  are exact integers. `ASFP8_BINCOUNT_CPU=0` restores PyTorch's path.
- **`mesh_bake_mps` (new):** the AO, normal and texture bakes' BVH ray casts
  (any-hit, closest-hit, closest-point), UV rasterizer and nearest-voxel search
  run as Metal kernels: 30–350× faster per call, with 0 mismatches against
  ComfyUI's torch loops. AO bake 18.6 → 0.3 s, normal bake 5.3 → 0.6 s, texture
  bake 19.4 → 3.6 s. `ASFP8_MESH_BAKE=0` restores the loops.
- **Trellis 2 sampler:** exact query-cached self-attention (16% faster per
  call, same bytes). The INT8 W8A8 kernel stands down for stock's bytes
  (`ASFP8_TRELLIS2_INT8=1` restores it). The fp32 DINOv3 conditioning keeps
  ComfyUI's attention (new `attn_router_mps.stock_default` scope).
- New `tests/test_trellis2_mps.py` and `tests/test_mesh_bake_mps.py`.

## November 9, 2026 — ComfyUI nightly `fca60fe7` (RelayVSR core) support

- **RelayVSR (new):** ×2 48.3 → 25.4 s, ×4 227.3 → 91.2 s on a 294-frame
  864×480 clip, byte-identical to stock (latent and frames).
  [Report](benchmarks/m5-ultra-relayvsr-nov09.md).
  - New `relayvsr_fast`: Kitchen's eager window attention runs as cached,
    batched tiles, with Kitchen's tiles and key order.
  - On M5+ the tiles run PyTorch's MPP prefill kernel with a bit-packed mask,
    and key blocks the mask fully hides are skipped (state-preserving).
  - The keyframe DiT keeps ComfyUI's INT8 W8A16 path. The pack's W8A8 kernel
    was about 20% slower here and changed bytes. New
    `int8_linear_kernel_mps.stand_down` context.
  - New `tests/test_relayvsr_fast.py` (byte equality with Kitchen's eager
    `window_attention`).

- **Regression:** 35 cases on master `fca60fe7` with PyTorch 2.15.0, Kitchen
  0.2.41 and frontend 1.58.5. Every case repeats its bytes and matches v0.44.2
  on the same torch; timings match after the repairs below.
  [Report](benchmarks/m5-ultra-comfy-nightly-fca60fe7-nov09.md).
- **Flux.3 / MOSS:** admit Kitchen 0.2.41, which adds `window_attention`,
  `memmove` and CUDA/HIP kernels; the eager paths are unchanged. MOSS also
  admits the new `ops.py` (`CombinedLinear` for INT8 Llama/Qwen 3.5
  projections). Flux.3 Base T2I 42.88 → 33.15 s; MOSS SFT 34.19 → 18.99 s.
- **YuE2:** admits the new `llama.py` (exact RoPE active again). Upstream now
  calls `linear_input_act(gate_up_proj, x, None)` where it called
  `gate_up_proj(x)`, which bypassed the INT8 Metal kernel on MPS. The pack
  keeps the module call; `ASFP8_INT8_PLAIN_LIA=0` restores the upstream call.
  8 s 9.41 → 5.39 s, full song 44.40 → 32.26 s, same bytes.
- **H3 exactness:** the DiT norm and Q/K RoPE kernels followed PyTorch 2.13's
  rounding. On 2.14+ they differed from the eager ops in about 21% of norm and
  18% of rotated values, by 1 BF16 ULP. They now reproduce native
  `F.rms_norm`'s reduction and single rounding, plus Kitchen's `addcmul` RoPE
  order: 0 mismatches on 2.14.1 and 2.15.0.
  [Details](benchmarks/m5-ultra-comfy-nightly-fca60fe7-nov09.md#h3-norm-and-rope-rounding).
  - The fix covers the block glue, the Q/K kernels, the INT8 QKV epilogue and
    the VAE weighted-norm multiply (unchanged output for production's unit
    scale).
  - A 4-step H3 exact run now equals `ASFP8_MINIMAX_FAST=0` in all compared
    tensors with `ASFP8_INT8_OPROJ_FUSE=0`; before the fix, 6 of 9 differed.
  - Speed is unchanged, and H3 output bytes change from earlier versions.
  - The 7 MiniMax GPU tests that failed since 2.14 now pass, and a new
    eager-parity test guards the kernels.
- **Exactness audit against stock:** each family was run with its fast
  modules on and off on this core, and the README numerics policy now lists
  both groups. [Audit](benchmarks/m5-ultra-comfy-nightly-fca60fe7-nov09.md#exactness-audit-against-stock).
  - Byte-identical to ComfyUI's own path: SDXL GEGLU, Qwen-Image 2.1, Krea2
    FFN pair, LTX 2.5 RoPE, flux-family `apply_rope`, VAE slice attention and
    the fixed H3 DiT path.
  - Changes output bytes (20–28 dB PSNR after sampling): Z-Image
    `lumina_attn_fast`, Flux.2 `flux_attn_fast`, Ideogram `ideogram_fast`,
    Krea2 `krea2_attn_fast`, LTX `ltx_fast`, Wan `wan_fast`, and the Wan/LTX
    VAE `conv3d_mps`/`wan_vae_fast`.
  - `ASFP8_DISABLE=<module>` restores ComfyUI's bytes for that stage.
- **DiT routes made stock-exact:** Z-Image, Flux.2, Ideogram 4, Krea2, LTX,
  Wan and Fibo 2.0 now equal their stock references in every compared tensor
  (Fibo 2's earlier "exact" was against the pack's previous output).
  [Causes and runs](benchmarks/m5-ultra-comfy-nightly-fca60fe7-nov09.md#dit-routes-made-stock-exact).
  - Causes: PyTorch 2.13-style norm rounding, a wrong default norm eps (MPS
    `eps=None` acts as 0), FMA-contracted RoPE, and attention inputs in a
    different layout (SDPA's bytes depend on strides). Flux.2's block glue
    also predated ComfyUI's Kitchen `adaln`.
  - LTX and Wan take their non-reproducible reductions (composite no-weight
    `rms_norm`, LayerNorm) from torch and fuse only the per-frame modulate.
  - Speed is unchanged except Flux.2 and LTX sampling, about 3–4% slower and
    still faster than stock. These models' output bytes change from earlier
    versions.
  - New `tests/test_dit_stock_parity.py`; the Flux block tests now require
    byte equality. The Wan/LTX VAE convolution modules remain accumulation-
    order changes.
- **SeedVR2:** admits the new VAE (adaptive slicing is CUDA only; the MPS
  slices are unchanged). Image 55.15 → 45.03 s, same bytes.

## November 9, 2026 — PyTorch 2.15.0 support

- **New default runtime:** PyTorch 2.15.0 (`d0f2af8b`) + torchvision 0.29.2,
  with reviewed PyPI wheel checksums for Python 3.11–3.14.
  [Report](benchmarks/m5-ultra-torch215-nov09.md).
  - Python 3.10 keeps 2.14.1 + 0.29.1, because PyTorch 2.15 has no 3.10 wheel.
  - Existing reviewed 2.14.0/2.14.1 installs are kept, not upgraded
    automatically. The README gives the manual upgrade command.
  - Fixed-seed outputs differ slightly from 2.14.1, because 2.15 changed
    native single-row linear, softmax and BF16/FP16 `addcmul`/`var`.
- **Every route admitted on 2.15.0:** the gates for the MPP query cache, H3
  schedules, Fibo 2, Flux.3, MOSS, Krea2, SeedVR2 and SDXL GEGLU now go through
  one reviewed-build check (`current_torch()`). The new `MppAttention.h` source
  hash is admitted; it differs only in include guards and new FP8/complex
  helpers. On 2.15 all 35 cases are byte-identical between routes on and
  routes off. Timings equal 2.14.1 in a same-session A/B.
- **Native FP8 decode:** on builds whose MPS `float8_e4m3fn` cast matches the
  LUT bit for bit (checked once on all 256 codes), BF16/FP32 decode uses the
  native cast. Results are byte-identical. `torch._scaled_mm` is 2.3–15×
  faster, Kitchen dequant 3.4–4.3× and transposed weight decode 33–44×. FP16
  and e5m2 keep the LUT. `ASFP8_FP8_NATIVE_CAST=0` opts out.
- **YuE2** is about 7% faster on 2.15 from native GEMV.
- The attention log line now names the running PyTorch release.

## November 8, 2026 — ComfyUI v0.44.2 support

- **Regression:** 35 cases on ComfyUI v0.44.2 stable (`e6515b16`) with Kitchen
  0.2.40 and frontend 1.57.6. Every case repeats its own bytes and matches
  November 1 in every compared tensor. Timings are in line with November 1.
  [Report](benchmarks/m5-ultra-comfy0442-nov08.md).
- **MiniMax H3 VAE:** upstream split `Attention.forward` into `attend`,
  `rms_rope` and `attention`, and the transformer block now calls `attend`
  directly. Our exact FP16 QK-norm/RoPE/layout path no longer recognized the
  decoder and stepped aside. It now wraps `attend`, and older cores keep the
  previous wrapper. H3 exact decode 11.85 → 10.43 s, same bytes.
- **MOSS-Image:** admits the new `ops.py` (legacy `fp8_linear` dtype fix only).

## November 1, 2026 — ComfyUI v0.43.2 support

- **Regression:** 35 cases on ComfyUI v0.43.2 stable (`423cbd20`) with Kitchen
  0.2.40 and frontend 1.57.4. Every case repeats its own bytes.
  [Report](benchmarks/m5-ultra-comfy0432-nov01.md).
- **Four guard repairs:** each route was reviewed against the new upstream
  sources and admitted. Every repaired case is byte-identical to its unrepaired
  run on the same core.
  - **Fibo 2.0:** the route follows the new `flux.math.rope` construction with
    NTK axis scales. Dev 38.23 → 31.65 s.
  - **MOSS-Image:** admits the new model, `ops.py` and Kitchen 0.2.40. The new
    edit references, reference K/V cache and attention bias keep the upstream
    path. The always-present `mask=None` no longer disables tile32 attention.
    SFT 34.17 → 18.92 s.
  - **Flux.3:** admits Kitchen 0.2.40, whose new fusions are CUDA/HIP only.
    Base T2I 43.31 → 33.38 s; 64-token prompt expansion 41.80 → 10.44 s.
  - **YuE2:** admits `llama.py` `c0156a93` (speculative tree decode only).
    8 s 7.68 → 5.86 s.
- **Upstream numerical change:** the Flux.2 VAE now runs in FP16 on MPS
  (`d07dff45`). Decoded images and encoded references for Flux.2, Ideogram 4,
  Flux.3, MOSS and Fibo differ from October 23 at about 55 dB, with a maximum
  difference of 4/255. All other compared tensors are unchanged.

## October 24, 2026 — Dense Metal on longer sequences

- Dense Metal (v3) now accepts up to **262,144 keys**; it was 65,536. That cap
  only protects v2, which accumulates P·V in INT32 across every key tile. v3
  merges each 64-key tile into FP32. Long or high-resolution H3 clips that
  previously fell back to exact attention for the whole run now use Dense
  Metal. On random BF16 attention the relative error rises smoothly, with no
  break at the old limit: 0.0245 at 60k keys, 0.0248 at 70k, 0.0285 at 131k and
  0.0307 at 200k. `dense_metal_v2` keeps its 65,536-key limit.
- The fallback warning now names Dense Metal and states the token count.

## October 23, 2026 — H3 attention presets trimmed, Veda removed

- **H3 Acceleration · Simple:** ten attention presets were removed. v3 beats
  Dense INT8 v1/v2 on error at equal or better speed. Dense QK INT8 / PV BF16
  was only 1.05–1.08× faster than exact. Hybrid balanced was never benchmarked
  on a full clip. VSA ComfyUI (64) was a comparison recipe, and SOL beat Veda
  at the same distance from exact. Ten remain: SOL conservative / balanced /
  fast / top-k wide / top-k all-step draft / hybrid fast, Dense INT8 v3
  protected / balanced / full experimental, and VSA FastH3 Omni (128).
- Saved workflows keep loading. Removed names map to the nearest remaining
  recipe, with a log line, on both the server and the frontend.
- **Veda removed entirely:** the backend, vendored runtime, predictor setup,
  workflow template, the `veda-mlx` extra, and its credits and notices. The
  tile-list Metal attention kernel VSA uses (our PyTorch MPP adaptation) moved
  to `_patches/h3_tile_attention_mps.py`. On the advanced node, saved Veda
  selections run SOL INT8. Workflows saved with the four Veda inputs have those
  positional values dropped on load.
- The advanced node keeps the Dense INT8 v1, v2 and floating-PV backends
  selectable; only their presets were removed.
- Renamed to show the Metal kernels: **SOL Metal** · conservative / balanced /
  fast / hybrid fast / top-k wide / top-k all-step draft, and **Dense Metal** ·
  protected / balanced / full experimental (the INT8 v3 kernel). VSA Metal ·
  FastH3 Omni (128) is unchanged. The former `SOL INT8 · …` and
  `Dense INT8 v3 · …` names still load and run the same recipes. The advanced
  panel's presets follow the same names.
- **Attention Backend (Apple Silicon):** `int8_dense_accurate` is renamed
  `dense_metal`, the same v3 kernel as the Dense Metal presets and the Metal
  counterpart to Comfy Kitchen's INT8 attention, and `int8_dense_approximate`
  is renamed `dense_metal_v2`. `dense_metal` is listed first. Saved workflows
  using the former names still load, and the frontend updates the values.
- **SOL Metal · hybrid fast** now runs its protected layers on the Dense Metal
  (v3) kernel instead of v1. On H3 at 480p it took 113.51 s (v1: 113.90 s, SOL
  fast: 114.32 s, exact: 145.50 s), with frame PSNR against exact of 17.43 dB
  (v1: 17.37 dB). Set `ASFP8_H3_HYBRID_DENSE=v1` to get the previous bytes back.
  [Report](benchmarks/m5-ultra-h3-hybrid-v3.md)

## October 23, 2026 — regression on nightly `7a283320`

- 35 workflow/mode/preprocessor cases run twice on the new dev instance (core
  `v0.42.0-19-g7a283320`, Kitchen 0.2.39). All are byte-identical to the
  October 19 regression, or for Fibo to its October 23 benchmark.
  [Report](benchmarks/m5-ultra-comfy042-nightly-oct23.md)
- Repair: YuE2's exact single-token RoPE stood down after upstream's top-p fix
  changed `llama.py`. The reviewed hash is now admitted (Attention/RoPE
  unchanged). 8 s control: **7.65 → 5.83 s**, identical bytes.
- H3 coverage this pass: exact, SOL INT8 fast and Dense INT8 v3 balanced. Wan:
  four-step only, with the 20-step time scaled from it.

## October 23, 2026 — Fibo 2.0

- New exact Fibo 2.0 route (Dev and Edit Turbo, INT8 ConvRot):
  - Joined CFG rows: both branches run as one batch-2 forward when the
    prompts share a gist count. The Perceiver, text cross-attention and
    modulation stay per branch.
  - Fused RMSNorm+modulate and RMSNorm+gate+residual passes, in PyTorch's
    RMSNorm reduction order.
  - tile32 attention for its 28 heads.
- Dev 1024², 30 steps, CFG 5: **88.49 s stock → 38.47 s (previous pack) →
  31.87 s**. Edit Turbo 1024², 4 steps: **16.19 → 7.38 → 6.61 s**. Latents
  and decoded frames are byte-identical to the previous pack.
- Roll back with `ASFP8_FIBO2_FAST=0`, or switch parts off with
  `ASFP8_FIBO2_CFG_JOIN`, `ASFP8_FIBO2_GLUE` and `ASFP8_FIBO2_ATTN`.
  [Report](benchmarks/m5-ultra-fibo2.md) · [Controls](docs/fibo2.md)

## October 23, 2026 — faster exact MOSS route

- MOSS-Image now joins the positive and negative CFG branches through every INT8
  projection. Attention, positions and text stay per branch. It also uses a
  128-row INT8 tile order for MOSS shapes, and 32-row exact attention tiles by
  default.
- SFT, 25 steps: 1024² **20.43 → 19.31 s** (6.2%), 1248² **32.39 → 31.37 s**
  (3.2%). Every latent and decoded frame is byte-identical to the previous
  route.
- Roll back with `ASFP8_MOSS_CFG_JOIN=0`, `ASFP8_MOSS_GEMM_SCHEDULE=0` and
  `ASFP8_MOSS_ATTN_MODE=exact`.
- Beta-tester contributions, re-verified here, all byte-identical:
  - MOSS: exact RMS/modulation memory-pass fusion and fused Q/K RMS + RoPE. On
    top of the route above, SFT 1024² **19.47 → 17.48 s** and 1248²
    **31.65 → 28.43 s**. The total since October 22 is 20.43 → 17.48 s (−14%).
  - Krea2 INT8: paired gate/up projections with a direct SwiGLU store
    (about 1% on the Turbo + LoRA fixture).
  - BF16-only MOSS FC1/SiTU pairing and 32-row Krea2 attention tiles. These
    need BF16 checkpoints, which we did not have for end-to-end tests here.
  - Switches: `ASFP8_MOSS_QK_FUSION`, `ASFP8_MOSS_RMS_MODE=original`,
    `ASFP8_KREA2_FFN_PAIR`, `ASFP8_KREA2_TILE32` and `ASFP8_MOSS_BF16_FFN_PAIR`.
- `ASFP8_MOSS_ATTN_MODE=int8_v3` adds the general INT8 attention as an opt-in
  MOSS mode. At 1248², 50 steps it saves about 2% (25 dB PSNR vs exact). The
  existing `dense_int8_floatpv` saves about 4% (28 dB). Both are off by default.
- An exact fused ConvRot rotate/quantize kernel was also built. It is
  byte-identical only on the matrix units, and slower, so it was not adopted.
  [Measurements](benchmarks/m5-ultra-moss-exact-combo.md).

## October 22, 2026 — opt-in INT8 attention for long sequences

- **v3 / `int8_dense_accurate`:** Kitchen-style numerics (Hadamard Q/K rotation,
  per-tile probabilities) at v2's end-to-end speed; real-activation error
  0.0100 vs 0.0238 (v2) at 44.7k tokens, level with the Kitchen policy. H3 15 s
  at full coverage 799.65 → 588.57 s; Dense INT8 v3 presets added, including
  **Dense INT8 v3 · balanced** (first 2 and last 1 of 20 steps exact).
- H3 dense INT8 presets no longer compute the exact text/reference/audio prefix
  in INT8 before recomputing it. Output is byte-identical. On OmniRef, 41k
  tokens, each preset call is about 30 ms faster: balanced now saves 0.14 s per
  quantized call, level with the Attention Backend node.
- New general M5 INT8 attention kernel: every key retained; 255-level
  probabilities, per-channel V scales, INT32 accumulation across key tiles with
  in-place integer rescaling. Never a default; exact routes are unchanged.
- Select it with **Attention Backend (Apple Silicon) → int8_dense_approximate**
  (any model using ComfyUI attention; unmasked D=128 calls with ≥8192 keys) or
  the H3 presets **Dense INT8 v2 · protected / full experimental**.
- MiniMax H3 864×480 / 20 steps, warm end to end: 15-second clip
  **799.65 → 604.97 s** (full) / 666.40 s (protected); 5-second clip
  143.9 → 129.4 s (full, two-run means). Real-activation operator error is about
  one third lower than the existing Dense INT8 kernel at equal or better speed.
- Wan 2.2 I2V 14B×2, 512×512 / 81 frames with the backend node: 20 steps
  **285.72 → 225.52 s**, four-step LoRAs 31.6 → 26.6 s, frames visually close
  to exact (cosine 0.994).
  [Measurements, quality and limits](benchmarks/m5-ultra-int8-attention.md).

## October 19, 2026 — updated-core compatibility repairs

- Restore the reviewed MOSS path on core `8f04fd6e` / Kitchen 0.2.39, adapting
  the new positional-options interface and preserving custom RoPE controls.
  The matched 1024² / 25-step probe falls from 34.39 to 22.53 s with identical
  captured output bytes; the final installed-copy check takes 22.30 s.
- Admit reviewed Kitchen 0.2.39 for Flux.3 and the changed Llama source for
  YuE2 RoPE. No new approximation or default attention change.
- Add cache-interface/passthrough tests; 69 focused tests pass against the
  actual updated core. Record restored SDXL/Wan cases and cross-version
  numerical/input limitations in the [regression report](benchmarks/m5-ultra-comfy0421-smoke.md).

## October 18, 2026 — MOSS CFG batching experiment closed

- Record byte-identical grouped CFG projection tests: 2.55% E2E improvement
  at 1024² and an inconsistent 0.19% at 1248². No runtime option was added.
- Keep the final joined-state screen separate from complete-render results;
  current defaults remain unchanged. [Benchmark report](benchmarks/m5-ultra-moss-cfg-projections.md).

## October 18, 2026 — optional MOSS dense attention tuning

- Add MOSS-specific dense INT8 QK/PV and INT8 QK/BF16 PV paths with direct
  input/output addressing, reduced preparation and smaller floating-PV query
  groups. All keys remain; no SOL. Existing exact attention remains the default.
- Add an independent exact 32-row query-tile option. Verify final latents/frames
  against exact, and verify each tuned INT8 mode against its preceding dense
  algorithm. Guard both packed and interleaved QKV value layouts.
- Reject larger floating key tiles, FP16 conversion and inconsistent direct-V
  gains. [Full-render results and visual comparisons](benchmarks/m5-ultra-moss-attention-tuning.md).

## October 18, 2026 — optional exact MOSS FFN fusion

- Add an opt-in FC1/SiTU matrix-output kernel with direct paired-column weight
  reads, unchanged BF16 rounding and no packed-weight cache. Full SFT renders
  retain identical latents/frames; gains are small and the default is unchanged.
- Reject the larger FC1/SiTU/ConvRot fusion after slower operator timings and
  numerical differences. [Measurements](benchmarks/m5-ultra-moss-ffn-epilogue.md).

## October 18, 2026 — Kitchen-style Metal research

- Added a disabled-by-default shared D128 BF16 INT8 attention prototype and an
  independent fused MOSS SiTU/ConvRot/quantization experiment. Both are
  non-bit-exact and rejected as accelerations after complete 25-step tests.
  Exact defaults and existing H3 presets remain unchanged.
- Pinned Kitchen 0.2.38 provenance, added local quantization/oracle tests and a
  standalone CUDA reference exporter/comparator. CUDA byte parity is unverified.
  [Implementation and results](benchmarks/m5-ultra-moss-kitchen-int8.md).

## October 18, 2026 — MOSS FFN dispatch audit

- Remove redundant FFN weight preparation on the reviewed MOSS path while
  retaining the same SiTU and INT8 module arithmetic. Known wrapper identities
  and core-source guards preserve fallback for unsupported combinations.
- Eliminate the unused 1.97 GiB prepared-weight cache on this path. Warm 1024²
  SFT results are 22.21 / 42.71 s at 25 / 50 steps; the change is below 1% E2E,
  so this is not a material speedup claim. Full captures remain byte-identical;
  72 focused tests pass. [Audit](benchmarks/m5-ultra-moss-execution.md).

## October 18, 2026 — MOSS SFT 1.5 MP

- Extend validated exact MOSS query reuse through 6,656 tokens. The user's
  1248×1248 workflow previously used ordinary PyTorch attention at this size.
- Warm optimized-to-optimized means: **35.27 → 34.07 s** at 25 steps and
  **68.41 → 66.73 s** at 50 steps, CFG 2.5. All complete sampler and decoded
  tensors match; direct SDPA checks cover real branch lengths and the new boundary.
- Matrix tile experiments remain uninstalled. The tested changes do not achieve
  the user-reported Blackwell timings. [Full report](benchmarks/m5-ultra-moss-15mp.md).

## October 18, 2026 — nightly regression and compatibility guards

- Retested 29 available workflow/mode/preprocessor cases twice on ComfyUI
  nightly `c06bf5f5` (after v0.41.3), PyTorch 2.14.1 and Kitchen 0.2.38.
  SDXL and Wan checkpoints were unavailable. SeedVR memory guards remained
  enabled; no memory watchdog tripped.
- Restored YuE2's exact single-token RoPE on the reviewed nightly source:
  full-workflow warm time recovered from 49.10 to 34.83 seconds, with identical
  tensors. Enabled the existing exact Flux.3 fusions/caches on reviewed Kitchen
  0.2.38: distilled/base T2I 5.79/33.38 seconds, edit 12.80/70.59 seconds.
  Repairs preserve the pre-repair nightly bytes; 46 focused tests passed.
- LTX and Flux.3 differ numerically from the previous core. Diagnostic replays
  of its quantized-linear dispatch restore the old bytes on LTX convolutional
  VAE and Flux.3 distilled T2I. That rollback is not installed. Other cases
  match their references. [Results and scope](benchmarks/m5-ultra-comfy0413-nightly-smoke.md).

## October 18, 2026 — MOSS-Image

- Added automatic MOSS-Image SFT/Base exact BF16 SiTU, split-half RoPE and
  modulation fusions, dense PyTorch query reuse, and bounded sampling-local
  weight/text/position caches. Full-step captures preserve the preceding
  optimized output bytes; standalone MOSS-only tests also preserve stock bytes.
- Sampling improves by about 37% over the preceding pack at 1024² / 25 steps.
  [Complete results and exactness boundaries](benchmarks/m5-ultra-moss-image.md).
- Tested on nightly ComfyUI `c06bf5f5`, PyTorch 2.14.1 and Kitchen 0.2.38 on
  M5 Ultra; the subsequent regression is documented above. Source/build guards
  retain existing paths on unreviewed stacks, explicit backend overrides or
  unsupported cases.
- New caches are phase-local and released on completion/interruption/failure;
  the tested prepared weights use about 1.97 GiB. Independent switches and
  memory controls are in the [MOSS guide](docs/moss-image.md).

## October 16, 2026 update

- Latest tested ComfyUI core is **v0.41.2**, with PyTorch **2.14.1** and
  Comfy Kitchen **0.2.37** on M5 Ultra. All 22 regression cases completed twice;
  captured outputs matched v0.40.0 and warm timing changes stayed between
  −2.6% and +1.2%. [Regression report](benchmarks/m5-ultra-comfy0412-smoke.md).
- Added automatic Flux.3 acceleration: phase-local prepared-weight reuse,
  exact RoPE and SwiGLU fusion, and Qwen3.5 prompt-expander weight reuse.
  Warm stock-to-optimized results are **12.12 → 6.17 s** distilled T2I,
  **69.15 → 35.47 s** base T2I, **21.94 → 13.35 s** distilled edit and
  **118.77 → 75.35 s** base edit. Edit comparisons use identical frozen
  expanded prompts; prompt generation separately improves from 116–117 s
  to about 10 s. Base uses 50 steps / CFG 3.5; distilled uses 16 steps / CFG 1.
  [Full benchmark and numerical scope](benchmarks/m5-ultra-flux3.md).
- New Flux.3 refinements preserve the preceding optimized implementation's
  tested latents and decoded bytes; this does not claim stock equivalence.
  Cache budgets, cleanup and independent switches are documented in the
  [Flux.3 guide](docs/flux3.md). The cast hook exists only during relevant phases.
- Added optional H3 INT8 QK / BF16 PV attention presets and their quality,
  timing and memory measurements. Existing exact defaults remain unchanged.
  [Attention report](benchmarks/m5-ultra-h3-floatpv.md).
- Published H3 QKV/FC1/SwiGLU experiments without enabling inconclusive or
  rejected candidates in production. [Fusion report](benchmarks/m5-ultra-h3-fusions.md).
- Updated third-party provenance, benchmark data and reproduction tools.

## October 13, 2026 update

- Corrected H3 Fast token reduction restores full spatial tokens earlier to
  address repeated outlines and horizontal banding observed in Turbo I2V.
  Saved Fast selections migrate to **Fast protected**. The independently
  selectable **Fast aggressive** recipe caps its deeper-reduction phase using
  the actual sampler schedule. Both remain optional approximations.
  [Correction](benchmarks/m5-ultra-h3-fast-token-fix.md) ·
  [Preset validation](benchmarks/m5-ultra-h3-token-dynamic.md).
- Added a narrowly gated exact attention schedule for long H3 sequences on
  the validated M5 Ultra / PyTorch 2.14.1 stack. A matched 10-second, 20-step
  workflow improves **412.03 → 399.21 s**, preserving video/audio latents and
  decoded output bytes. [Report](benchmarks/m5-ultra-h3-long-exact.md).
- Published attention pipeline, hardware-counter and matrix-execution research
  with reproduction tools. Candidates without a repeatable complete-workflow
  gain remain experiments; they are not enabled in production.
  [Benchmark index](benchmarks/README.md).
- Expanded token-policy, legacy-workflow and attention-routing regression
  coverage, and documented latent-upscaler usage after the ComfyUI upgrade.

## 1.1.0 release candidate — October 10, 2026

This candidate includes the automatic tested-runtime setup already on `main`,
the accepted October kernel refinements, and the release documentation/licensing
pass. No repository visibility change or push is part of this candidate commit.

### Inference changes

- Krea2 1MP: narrowly gated M5 Ultra INT8 output tiles reduce the matched
  optimized control from **6.24 to 6.13 s** end-to-end. Twenty native tests,
  actual GEMM checks and prompt/seed fixtures preserve the preceding optimized
  outputs. [Report](benchmarks/m5-ultra-krea2-oct2026.md).
- Ideogram 4 1MP: independent attention output-channel tiles and projection-specific
  INT8 schedules reduce the matched optimized control from **18.41 to 17.78 s**,
  preserving sampler and decoded bytes. Seventy-one native tests cover the accepted
  changes and related paths. Relaxed attention remains research-only.
  [Report](benchmarks/m5-ultra-ideogram-h3-oct2026.md).
- Further H3 exact candidates did not establish a repeatable complete-workflow
  win and were not promoted. Existing optional modes remain selectable.

### Distribution and documentation

- Root license now matches the combined GPL v3 source distribution. Original MIT,
  BSD and Apache notices remain, including the exact original FP8 MIT notice.
- Added missing full notices, corrected source provenance/package identity and
  preserved resolved dependency notices in optional super-resolution builds.
- README reduced from **2,235 to 291 lines**. Historical experiments moved into
  benchmark reports; kernel/settings/numerics/control details have dedicated
  references. Installation, support limits, current timings and troubleshooting
  remain on the front page.
- Added a [privacy audit](docs/privacy-audit.md), documenting machine-path and
  historical-email disclosures and the limits of metadata-only media screening.

### Validation

- **1,017 CPU tests passed**, with **515 native/GPU tests deliberately skipped**.
  The broad run passed 1,013 tests; four localhost HTTP tests initially hit the
  sandbox's socket-binding restriction and then passed in a permitted targeted
  rerun. MPS availability was disabled in the test process; no inference job ran.
- **23 frontend tests passed** with Node 26.10.0.
- Validated **23 notice hashes, 77 pinned vendor files and 71 runtime origins**.
- All local file links in 56 Markdown documents and their linked Markdown
  fragments resolve; package TOML parses and `git diff --check` passes.
- Privacy findings and scope are recorded in the linked report. Remote `main`
  matches the audited base revision; GitHub has no additional branches/tags,
  release assets, Actions runs, issues, PRs, discussions or forks at audit time.

GPU kernel and workflow measurements above are the earlier accepted October
tests; this documentation pass does not claim new GPU measurements or broader
Mac support.
