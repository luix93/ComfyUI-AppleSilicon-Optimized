# Text generation (prompt enhancers) — M5 Ultra

## December 16, 2026: reading the quantized weights directly

ComfyUI v0.48.2, PyTorch 2.15.0, Kitchen 0.2.43, M5 Ultra (80 GPU cores, 256 GB).

The December 4 cache (below) converts a quantized encoder to BF16 once per
generation and keeps the copy. One-token steps now multiply by the INT8 or 4-bit
weights themselves and keep no copy (`textgen_direct`), and the layers of Qwen3,
Qwen3-VL and Qwen3.5 run as fused kernels (`textgen_block`). Both return the bytes
of the converted path. `CLIPLoader → TextGenerate`, 200 tokens, second run in one
session, MTP off or not supported unless noted:

| Encoder | Before | Now | Peak memory before | Now |
|---|---:|---:|---:|---:|
| Qwen3-VL 8B INT8 ConvRot (Ideogram 4.6) | 30.7 tok/s | **53–55 tok/s** | 30.9 GiB | **17.0 GiB** |
| Qwen3-VL 4B INT8 ConvRot (Krea 2, Flux.3) | 43.0 | **79–80** | 18.1 | **7.1** |
| Qwen3-VL 4B FP8 scaled | 41.5 | **74** | — | 13.9 |
| Qwen3 4B BF16 (Z-Image) | 45.4 | **79** | — | 8.8 |
| Gemma 4 E2B INT8 ConvRot (LTX 2.5) | 47.0 | **59–61** | 32.8 | **7.6** |
| Gemma 4 12B INT8 ConvRot | 22.8 | **24.7** | 38.4 | **17.5** |
| Qwen3.5-9B INT8 ConvRot | 28.3 | **33–34** | 36.8 | **22.3** |
| Qwen3.5-9B 4-bit | 27.4 | **29.4** | — | — |
| Qwen3.8-27B 4-bit (FastPan2) | 10.2 | **11.3–11.5** | 90.7 | **37.9** |
| Gemma 3 12B FP4, Qwen3.5 2B BF16 | 15.3 / 89 | 15.3 / 84 | unchanged | unchanged |

**Ideogram 4.6's magic prompt** (two passes, 1,547 tokens): 49.0 → **25.8 s**,
peak 36.0 → 22.5 GiB.

**Multi-token prediction** (Qwen3.5's default) multiplies several rows per step,
where a converted copy is faster as long as it fits. With MTP `3`:

| Encoder | Converted copy | Quantized weights | Peak memory |
|---|---:|---:|---:|
| Qwen3.5-9B INT8 ConvRot | 44.3 tok/s | 41.8 tok/s | 36.8 → **22.3 GiB** |
| Qwen3.8-27B 4-bit | 16.2 | 15.0 | 90.7 → **37.9 GiB** |

The pack makes the copy only when it fits in memory that is free at that moment,
and otherwise reads the quantized weights. Before this change a Mac without that
room converted the layers that did not fit for every token (4.7 tok/s for the 9B
with an 8 GiB cap), or ComfyUI unloaded another model to make room.

**Same tokens.** Token ids are identical with the feature on and off for two seeds
of all 13 configurations, and for the four magic-prompt passes. That is the weaker
check: the kernels are tested on products whose value is nothing but accumulated
rounding error, for 1 to 8 rows, for both weight formats, and for the attention
at lengths from 1 to 12,000. All agree bit for bit.

**What had to be found.** The December 14 text below says that reading INT8 weights
directly would change the arithmetic. It does not have to: PyTorch 2.15's matrix-vector kernel is
published source, and the addition order of the matrix unit (used for several rows)
was recovered with three-term probes. The order table is in the
[kernel reference](../docs/kernel-reference.md#one-token-decode-from-the-quantized-weights-textgen_direct-textgen_block).

**What is left.** The fused Qwen3 layers take about 13 ms per token for the 8B, of
which about 10 ms read the weights. Qwen3.5's attention layers and Gemma's layers
still run ComfyUI's separate operations. The 4-bit decode costs as much as reading
BF16, so it saves memory and little time.

Not measured on a Mac with less memory or an older GPU. There, a self-test decides
per format whether the one-row and several-row kernels match PyTorch; a format
that fails keeps the converted path.

# Text generation — M5 Ultra, December 4, 2026

ComfyUI v0.47.1, PyTorch 2.15.0, Kitchen 0.2.42, M5 Ultra (80 GPU cores, 256 GB).

What is timed: one `Generate Text` node (`TextGenerate`, `TextGenerateV2`,
`TextGenerateLTX2Prompt`), from the saved workflow where one exists, otherwise a
`CLIPLoader → TextGenerate` graph with a one-line prompt. Sampling settings are
the workflow's own (MTP `auto` unless noted). The token limit is lowered to 200
(pack) or 40–60 (unpatched) so the slow configurations finish; the rate includes
prefill and, with the cache, preparing the weights.

- **Unpatched:** ComfyUI without the pack. The encoder runs on the CPU.
- **Pack before:** this pack with `ASFP8_DISABLE=textgen_cache,qwen35_decode`.
- **Weight cache:** the generation-scoped prepared-weight cache (`ASFP8_TEXTGEN_CACHE`).
- **Live slots:** plus Qwen3.5's decode step on live token slots only, in PyTorch
  (`ASFP8_QWEN35_DECODE`, with `ASFP8_QWEN35_DECODE_KERNEL=0`).
- **Pack now:** plus that step fused into two Metal kernels per layer (December 14).

| Encoder (workflow) | Unpatched | Pack before | Weight cache | Live slots | Pack now |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B INT8 ConvRot (MOSS Turbo) | 1.0 tok/s | 2.7 tok/s | 22 tok/s | 30–31 tok/s | **38–39 tok/s** |
| Qwen3.5-9B 4-bit GPTQ (MOSS) | 0.5 | 2.0 | 22 | 28–30 | **38** |
| Qwen3.5-9B INT8 ConvRot, thinking (H3 Image) | 0.7 | 2.4 | 21 | 28–29 | **35–37** |
| Qwen3.5-9B INT8 ConvRot with an image, MTP off (Flux.3) | 0.5 | 13.6 | 13.6 | 21 | **25–26** |
| Qwen3.5 2B BF16 | 4.7 | 37 | 32–38 | 56–64 | **75–94** |
| Gemma 4 E2B INT8 ConvRot (LTX 2.5) | 2.0 | 3.4 | **41–47** | 46–47 | 46–47 |
| Gemma 4 12B INT8 ConvRot | 0.5 | 1.5 | **19–20** | 19–22 | 19–22 |
| Gemma 3 12B FP4 mixed | 0.3 | 0.3 | **11.6** | 11.6 | 11.6 |
| Gemma 3 12B FP8 | 1.9 | 20.6 | 18–21 | 21 | 21 |
| Qwen3-VL 8B INT8 ConvRot | 0.7 | 2.0 | **26–28** | 27 | 27 |
| Qwen3-VL 4B FP8 scaled | 2.4 | 21.7 | **39.7** | 39.7 | 39.7 |
| Qwen3-VL 4B INT8 ConvRot (own decode cache) | 1.3 | 39.7 | 36–40 | 36–40 | 36–40 |
| Qwen3 4B | 6.0 | 45.7 | 44–46 | 44–46 | 44–46 |

The last two columns differ only for Qwen3.5; the other rows were not re-run on
December 14.

Qwen3.5-9B on MOSS by MTP setting, 200-token limit:

| MTP | Weight cache | Live slots | Pack now |
|---|---:|---:|---:|
| `auto` (workflow default) | 22 tok/s | 30–31 | **38–39** |
| `3` | 21–25 | 32–35 | **41** |
| off | 14.2 | 22.5 | **27–30** |

Qwen3.5 2B, 100 tokens: off 49 → 65–70, `3` 70 → 74–99.

## Same tokens

With MTP off or pinned (`2`–`5`, the tree modes), the generated token ids are
identical at the same seed across every column above: cache on and off, the
stand-in, the live-slot path and the kernels. Checked for every encoder row,
and for Qwen3.5-9B with MTP off, `3`, `5`, `tree2s1`, `tree3s1` and `tree4s1m8`.

The full MOSS Turbo workflow with the enhancer on (MTP `3`) gives identical
generated text, conditioning, latent and pixels in all of them: 97.4 s
originally, 21.0 s with the cache, 15.7 s with live slots, 17.2 s first run
with the kernels (text generation 88.9 → 8.3 → 7.0 → 5.0 s for 205 tokens).

**MTP `auto` is not reproducible, with or without the pack.** ComfyUI picks the
draft shape from wall-clock step times (`time.perf_counter`), so the sampled
text for a seed depends on how fast the machine ran: it can change between two
runs of one build, and it does change when a step gets faster. The arithmetic
is the same; the schedule is not. Use a pinned MTP mode or `off` when a prompt
must come out the same.

Unpatched ComfyUI runs these encoders on the CPU, whose floating-point results
differ from MPS, so its tokens differ from the pack's. That placement difference
predates this change.

## Where the time went

**1. Converting the weights for every token.** A quantized or scaled checkpoint
is converted to floating weights inside `cast_bias_weight` on every forward, so
each token repeated the conversion of the whole model, about nine tenths of the
time per token for Qwen3.5-9B. The cache keeps the converted weights for the
length of one generation call.

**2. Qwen3.5's decode step doing eight times the work.** Its linear-attention
layers decode through two Kitchen CUDA kernels. Off CUDA, Kitchen runs a PyTorch
stand-in that keeps the control vector on the device, so it replays all eight
token slots on every step and masks the dead ones. Counted with a dispatch hook,
that was about 7,000 device operations per generated token, against 250
projections. ComfyUI builds the control vector on the host, so the pack reads
which slots are live and runs the same operations on those only: about 2,400
operations per token.

**3. The same step as 70 separate operations per layer.** Two Metal kernels per
layer now do it: the conv step, and gates + replay + delta rule + RMS norm +
gate. Bit-for-bit equality needed what MPS actually computes for each
operation, measured on a million samples or more each:

| Operation | What reproduces it |
|---|---|
| `einsum("bhk,bhkv->bhv")`, 128 terms | 64 lanes, each `fma(a[j+64], b[j+64], a[j]*b[j])`, adjacent tree |
| `mean(-1)` over 128 | 32 lanes summed in sequence, adjacent tree, divided by 128 |
| sum over the 4 conv taps | `(t0 + t1) + (t2 + t3)` |
| `exp`, `log`, `sqrt` | Metal `precise::`; `rsqrt` is `1 / sqrt` |
| `softplus` | `x > 20 ? x : log1p(exp(x))` with the log1p of PyTorch's `c10/metal/utils.h` |
| `sigmoid`, `silu`, the conv activation on BF16 | lookup tables over all 65,536 inputs, filled by PyTorch |
| BF16 product, fp32 → BF16 | fp32 product, one round-to-nearest-even |
| `square().sum(2)` over a middle axis, 128 terms | not identified: stays a PyTorch call |

Against Kitchen's stand-in and against the live-slot path, state, side-buffer
rows and layer output are identical in 1,440 randomized steps (chains and MTP
trees, 2B / 9B / 27B head counts, `-0.0` and denormal state values). Because
these orders belong to this PyTorch and macOS, the first decode of each layer
shape runs 20 random steps through both paths (about a second, once per
ComfyUI start) and keeps the kernels only on a full match.

Per decoded token for Qwen3.5-9B, MTP off: about 7,000 → 2,400 → 670 device
operations, and 70 → 44 → 28 ms.

## What is left

*(As of December 14; superseded by the December 16 section above.)*

**Qwen3.5 is at the floor of exact arithmetic.** With MTP off the GPU now works
about 22 ms per token, and reading the 17 GiB of BF16 weights takes about 20 ms
(0.75–1.1 TB/s in a standalone single-token projection benchmark). MTP verifies
several tokens per pass over the weights, which is why `auto` and `3` are
faster than off. Fewer bytes per token means INT8 weights read directly, which
changes the arithmetic.

**The other encoders still pay dispatch overhead.** Gemma 4 E2B and Qwen3-VL 8B
issue about 1,000 operations per token; their weights need about 11 and 20 ms,
and a token takes 21 and 36 ms. Kernels like the ones above would have to be
written per family (attention decode, norms, RoPE); not built.

## Memory

The cache holds two bytes per converted parameter: 17.1 GiB for Qwen3.5-9B,
on top of the 10 GiB encoder. With idle-buffer release forced on
(`ASFP8_TEXTGEN_TRIM=1`, what a memory-short Mac selects automatically) the
MOSS enhancer holds about 28 GiB while generating, with a 35 GiB transient
while the weights are prepared, and returns to the encoder's 10 GiB afterwards.
Speed with release on: 20–22 tok/s (measured before the decode-step change).

Capped at 8 GiB (`ASFP8_TEXTGEN_CACHE_GIB=8`), 98 of 209 layers are kept and
the rest convert per token: 4.7 tok/s.

Not measured on a Mac with less memory than this one. The budget and release
decisions for 16–48 GB machines are covered by unit tests on the arithmetic
only.
