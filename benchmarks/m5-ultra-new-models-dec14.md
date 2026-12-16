# Models added in ComfyUI v0.48 on the pack

December 14–15, 2026 · M5 Ultra 80 GPU / 256 GiB · ComfyUI v0.48.2 · PyTorch
2.15.0 · Kitchen 0.2.43. INT8 ConvRot checkpoints where one is published.

Timings are from the night of December 14–15 with the GPU otherwise idle: the
pack first, unpatched ComfyUI a few hours later, the Direct3D-V3 work after
that, the FastPan2 work on December 15. Each value is the run after the first,
end to end, unless it says otherwise.

| Model (workflow) | Unpatched | Pack | Ratio | Bytes |
|---|---:|---:|---:|---|
| Ideogram 4.6 text-to-image, 2 MP, 12 steps, magic prompt off | 33.4–33.6 s | **22.7–22.8 s** | 1.47× | equal to the Ideogram route switched off |
| Ideogram 4.6 edit, 12 steps, magic prompt off | 22.6–22.7 s | **11.7–11.8 s** | 1.93× | equal to the Ideogram route switched off |
| FastPan2 image-to-video, 1248×800, 121 frames, 8 steps with the prompt rewriter | not completed (see below) | **132 s** (194 s on December 14) | — | VSA2 sparse attention as the model is trained, where ComfyUI on a Mac falls back to dense (see below) |
| FastPan2: VAE decode | 41.6 s | **26.2–26.4 s** (32.8–33.2 s on December 14) | 1.58× | equal to the December 14 pack decode |
| Direct3D-V3 refine, 512 → 1024 → 1536, 15 steps each | 396–405 s | **105–106 s** | 3.8× | every node equal to ComfyUI's own path with PyTorch attention |
| BiRefNet v2 (DIS5K) | 3.8–3.9 s | **0.2–0.3 s** | 11–20× | not compared (CPU against GPU) |

Unpatched ComfyUI runs the text encoders and BiRefNet on the CPU, so its
conditioning differs from the pack's. Byte comparisons are therefore against
the pack with a route switched off, or against "ComfyUI's own path": the pack
reduced to GPU placement, started with `--use-pytorch-cross-attention`.

## Ideogram 4.6

Same architecture as Ideogram 4 (18 heads × 256) with VAE-latent reference
tokens. The existing exact Ideogram route engages unchanged: fused block glue,
split-half RoPE and the D=256 attention kernel. Per block at 2 MP (8,400
tokens): attention module 41 → 38 ms, the rest of the block 42 → 18 ms. The
attention kernel is close to unpatched at this length; the gain is the INT8
MLP path.

The magic prompt (Qwen3-VL 8B with the 4.6 LoRA) writes 1,400–1,800 tokens in
two passes. With the text-generation weight cache it runs at 29–31 tok/s
(46–62 s per image); it is most of a text-to-image run (78–89 s end to end
over three seeds, sampling 24–28 s). Unpatched ComfyUI generates on the CPU at
about 0.7 tok/s for this encoder (measured on December 14, not repeated).

The checkpoint is licence-gated on Hugging Face; the files were downloaded by
the user and match the published sizes.

**December 15:** the exact 256-wide attention kernel's two-pass output tiling
now covers every length (it was limited to 4,096–4,608 tokens). Text-to-image
at 2 MP in a same-session A/B: sampler 22.55 → 21.77 s, end to end 23.0 →
22.2 s, same bytes for three seeds. A block is 57 ms: attention with its
projections 38 ms, feed-forward 17 ms. PyTorch's attention kernel runs 256-wide
heads at 13.5 TMAC/s where 128-wide heads reach 47; the pack's exact variant
reaches 24.5. The magic prompt is unchanged.

**December 16:** text-to-image with the magic prompt takes 50 s at 2 MP where it
took 77 s (same session, same seed, all nodes equal).

- The magic prompt reads the INT8 weights directly and runs fused layers: two
  passes with 1,547 tokens 49.0 → 25.8 s, about 60 tok/s against 31, peak
  36.0 → 22.5 GiB, same tokens
  ([text generation](m5-ultra-text-generation.md)).
- The 256-wide attention shares one softmax between two SIMD groups: 24.6 →
  17.6 ms per call at 8,100 tokens (34 TMAC/s), same bytes from 2,048 to 16,391
  tokens. Sampler in both A/B orders: 21.57 → 19.07 s and 22.01 → 18.93 s.

## FastPan2

PAN2 (4096 wide, 32 heads × 128, 44 blocks) distilled to 8 steps, with a
Qwen3.8-27B prompt rewriter and the Wan 2.2 VAE. 30,238 tokens at 121 frames.

- The template routes the model through `BlockSparseAttention` (VSA). Its
  kernels are CUDA-only, so on a Mac the node declines every call and runs the
  function ComfyUI hands it: the startup default, sub-quadratic attention. The
  pack's router now gives the node its own dense attention instead. Per block:
  attention 325 → 131 ms, block 573 → 344 ms. The latent equals the same graph
  without the node, byte for byte.
- Before that fix the pack sampled no faster than unpatched ComfyUI (26.8
  against 27.6 s per step, both measured on December 14 with the GPU shared).
- Prompt rewriter: 402 tokens at 14 tok/s (28–29 s) with the weight cache and
  the Qwen3.5 decode kernels. The cache holds 52 GiB for this 27B encoder.
- Full workflow, second run: **194 s** (sampling 128 s, decode 33 s, rewriter
  29 s). The first run, which loads everything, took 220 s.
- Unpatched ComfyUI runs the rewriter on the CPU: 453 tokens took 2,734 s
  (0.2 tok/s). A 2-step run of the same graph took 2,874 s end to end, with 64 s
  in the sampler (model load included) against the pack's 41 s. Its second run
  hit the harness's 90-minute cap, so there is no unpatched figure for the
  8-step workflow and no warm unpatched step time from this pass.
- Peak memory with the pack: 113 GiB on the first run, 142 GiB on the second,
  most of it allocator pool left from the 27B encoder's weight cache.

**Against ComfyUI's own path** (2 steps, fixed prompt, rewriter dropped):

| | ComfyUI's own path | Pack |
|---|---:|---:|
| Sampling, per step | 20.1 s | 15.0–15.2 s |
| VAE decode | 40.1–41.1 s | 32.9 s |

- With the pack's INT8 kernel off, the sampler's latent equals ComfyUI's own
  path byte for byte, at its speed (20 s per step). The kernel is the pack's
  usual W8A8 path for INT8 ConvRot models; ComfyUI on a Mac runs them weight-only
  (W8A16). It is kept here because it is 25% faster, as on the other INT8 DiTs.
- The image encode and the decode differ through the pack's 3D-convolution
  route, which changes the accumulation order of every video VAE.
- The prompt encode differs in the low bits: the pack hands the INT8 text
  encoder dequantized weights where ComfyUI's own path keeps them integer.

### December 15: sparse attention, feed-forward, RoPE, VAE norm

| | December 14 | December 15 |
|---|---:|---:|
| Sampling per step (2 steps, fixed 23-token prompt) | 15.5 s | **8.55 s** |
| Block (44 per step) | 352 ms | 194 ms |
| VAE decode, 121 frames | 34.6 s | **26.2 s** |
| Full workflow, second run | 194 s | **132 s** |

The 132 s are 73.5 s of sampling (9.2 s per step with the rewriter's long
prompt), 26.4 s of decode and 28.6 s of prompt rewriter. Peak memory is
unchanged (102 GiB first run, 145 GiB second).

- **VSA2 on Metal** (`pan2_vsa2`): 15.5 → 9.1 s per step together with the
  next item. FastPan2 is trained with VSA2 sparse attention and the template's
  `Model Sparse Attention` node asks for it, but ComfyUI has kernels for it on
  CUDA only, so on a Mac every block ran dense attention. The pack now runs the
  operator ComfyUI defines (Kitchen's `vsa2_attn`): a call takes 43–45 ms
  against 143 ms dense.
  - Against Kitchen's full-precision definition on inputs captured from blocks
    0, 20 and 43: identical tile selection (about 255,000 pairs per call) and
    91–92% of output values byte-equal, the rest one BF16 step away.
  - End to end over 2 steps, the latent is 44 dB from a run on the definition
    itself (which takes 3 s per call); the dense fallback is 32 dB from it.
  - This changes what a Mac produces for this workflow: it is now the
    attention the model was distilled with, not dense. `ASFP8_PAN2_VSA2=0`
    restores the dense fallback. A graph without the node is unaffected.
- **Feed-forward second layer**: 15.5 → 13.2 s per step on its own, same
  bytes. ComfyUI's quantized branch cast the 4096 × 32768 weight on every call
  before reaching the pack's INT8 kernel; the call now goes there directly.
  LTX and Wan use the same branch.
- **q/k RMSNorm + RoPE** in one exact Metal pass: 9.1 → 8.55 s per step, same
  bytes for three seeds.
- **Wan 2.2 VAE decode** 34.6 → 26.2 s, same bytes: the channel-norm kernel was
  slower than PyTorch's own op at this decoder's shapes (9.8 s of the decode).
  A variant with one spatial value per thread is byte-identical and faster at
  every Wan 2.1 and 2.2 decoder shape. The 20 s left is convolution.

Left: the feed-forward's GELU and rotation ahead of its second matmul (about
20 ms of a 194 ms block; a fused pass would change the rounding class), the
LayerNorm (12 ms, no kernel reproduces MPS's reduction), and the 27B rewriter,
which is bandwidth-bound on its 52 GiB weight cache.

**December 16:** the GELU between the two feed-forward layers moved into the first
layer's kernel (same latents, 17.39 → 16.92 s for two steps). The rewriter can run
from its 4-bit weights without the 50 GiB converted copy:

| Full workflow, second run | Total | Rewriter | Sampler | Decode | Peak footprint |
|---|---:|---:|---:|---:|---:|
| converted copy (default here: it fits) | 136.3 s | 29.0 s | 75.9 s | 26.1 s | 142 GiB |
| 4-bit weights read directly | 137.7 s | 37.8 s | 69.8 s | 26.3 s | 86 GiB |

Both ran after two hours of other benchmarks; the 132.4 s of December 15 was
measured on a cooler machine. The pack picks the second form by itself when the
copy does not fit in free memory. Not measured on a smaller Mac.

## Direct3D-V3

A mesh refiner: coarse mesh plus a front image, three stages. Sparse SDF
transformer, 1536 wide, 16 heads × 96 in FP16, self-attention split into cubic
windows. 6,221 / 25,398 / 57,809 tokens on the test mesh.

| Part | Unpatched | Pack, first pass | Pack now |
|---|---:|---:|---:|
| Conditioning (DINOv3, voxelization) | 33.5 s | 9.4–9.6 s | 2.0–2.1 s |
| Stage 512 / 1024 / 1536 sampling | 9.3–10.2 / 57.0–57.2 / 236–242 s | 7.8–8.4 / 34.6–35.2 / 93.5–93.7 s | 6.9–7.2 / 25.0 / 67.3–70.4 s |
| Upsample stages (decode + voxelize) | 13.3–14.7 / 39.0–39.9 s | 13.9–14.5 / 40.0–41.8 s | 0.3 / 0.8 s |
| Whole refine | 396–405 s | 202–204 s | **105–106 s** |
| Peak memory | 69–77 GiB | 27–31 GiB | 19.6 GiB |

What changed after the first pass:

- **Staging.** 60 of the 65 s outside the samplers was one closest-point search
  over the mesh, the SDF of each stage's voxelization. The pack already had an
  exact Metal traversal for that function; the Direct3D-V3 nodes hold their own
  reference to it and now get it too.
- **INT8.** ComfyUI's own path with PyTorch attention sampled faster than the
  pack (76 against 93 s for the 1536 stage) and the pack's bytes differed from
  it: the W8A8 kernel is slower than ComfyUI's W8A16 for this model. It stands
  down inside Direct3D-V3, as it does for Trellis 2 and RelayVSR.
- **Image encoder.** The fp32 DINOv3 encode has 1,029 / 4,101 / 9,221 tokens.
  From 4,096 the attention router sent it down routes that changed its output
  and were not faster. It takes ComfyUI's PyTorch attention at every length.
- **Attention.** PyTorch's attention kernel with the query loads hoisted,
  instantiated for 96-wide FP16 heads: windows from 4,096 tokens (7–15% faster
  per call), cross-attention 1.09–1.5×. Same bytes.
- **RoPE** as one Metal pass with the eager chain's arithmetic. Same bytes.

With these, every node equals ComfyUI's own path (174.8 s for that path, a
single run). The first pass's 2× over unpatched ComfyUI came from the attention
backend alone: unpatched ComfyUI uses sub-quadratic attention on a Mac.

Where the 1536 stage went before the cross-attention and RoPE changes (72 s):
window attention 26%, the MLP on ComfyUI's INT8 path 16%, the SDF decoder 12%,
cross-attention 10%, RoPE 6.5%, window gather and scatter 7.5%, the
projections 5%, the rest in block glue. Those two changes took it to 67–70 s.

Only V3 loads on v0.48.2; V3-1.1 needs a newer core and was not downloaded.

## BiRefNet v2

Runs on the GPU with the pack, on the CPU without it. No model-specific work.

## Harness

`diagnostics/new-models-dec14/`: `ui2api.py` converts a workflow template to an
API graph from `/object_info`; `run.py` replays it with or without the pack and
records per-node time, memory, output hashes and text-generation rates.
