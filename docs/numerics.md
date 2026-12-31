# Numerical behavior and reference paths

Exactness is stated against a particular reference implementation, dtype,
shape and stack. It is not a blanket guarantee that every optimized output
matches vanilla ComfyUI. The retained test counts below are historical;
see the release notes for release-candidate validation.

## INT8 Metal Dense Attention

The [ComfyUI preference](int8-attention.md) is off initially. Its automatic
path uses the tiled INT8 kernel on eligible BF16 and FP16 attention. All keys
participate. The activations, probabilities and value products are quantized,
so a fixed seed can produce different details and text. A 256-channel head
uses two independent 128-channel rotations with a common quantization scale.
Grouped queries read their shared KV head directly. The
[M5 Ultra report](../benchmarks/m5-ultra-dense-default.md) separates
complete images from timing-only samples.

## H3 Spark Metal

This experimental route is approximate. It uses 64-row groups per head,
a sampled uncentered query moment, its diagonally reordered rank-32
Cholesky factor, a stable balanced partition and an entropy-weighted
representative for each unselected tile. Selected video-query products
use INT8 Q/K and INT8 probability/value operands with INT32 products and
FP32 online normalization. The probability scale is local to each tile.
Summary keys are quantized and summary values use FP16 operands.
Both paths contribute to the same normalization. The output is stored
as BF16 in original row order.

Mixed boundary tiles have the same direct full-precision query treatment
as text and audio. For these queries the source K/V sequence stays in
original order. MPS changes reductions at short query lengths, so tails of
one to eight rows use a separate dense call. The protected queries can
still change downstream as the rest of the sequence evolves.

The planner and scoring tensors are local to the call. A failed
factorization retains ordinary row order for that head and the console
reports its count. A failed device check keeps the run dense. Compare
saved captures using [the replay utility](../dev/bench_h3_spark.py).
See [method and results](../benchmarks/m5-ultra-h3-spark-dec29.md) for
the difference between per-head and whole-tensor error.

## Lanczos resizing

ComfyUI [changed Lanczos](https://github.com/Comfy-Org/ComfyUI/commit/3640a9fa)
after the v0.50.0 tag. The new path interpolates floating-point values.
The previous code converted samples to 8 bits before resizing. A fixed seed
can produce a different edit, depth map or upscaled video if a graph uses
Lanczos. Changing the sampler will not restore the old input.

- With the default `ASFP8_LANCZOS=auto`, the pack keeps the current color
  values. A fully opaque input can interpolate to just under 1 and export
  as 254. For a float32 or float64 image with an entirely opaque alpha
  plane, the pack sets just the resized alpha plane to 1. This test runs
  separately for every image. Any transparency preserves the core's
  entire result for that image.
- `ASFP8_LANCZOS=native` leaves all core resize values unchanged.
- `ASFP8_LANCZOS=pillow` reproduces the v0.49.1 conversion and Pillow
  resize on the reviewed core for masks and images with one through four
  channels. The switch applies to the whole process. Set it before
  starting ComfyUI and unset it for new work.

Both changes require the reviewed ComfyUI function on a Mac with MPS
and apply only during inference. The automatic correction also requires
the rounding issue to reproduce in a small test at startup.

## Numerics policy

Numerical contracts, stated per patch:

- **Bit-exact**: all FP8 decodes, the int8 W8A8 kernel (including long-M
  scheduling and suffix dispatches), `fold_taps`, the conv3d channel fold
  (single fp32 accumulation = conv3d's own numerics), and the D=256 fused
  o-projection pre-pass in default mode. H3's LoRA-aware QKV partition
  epilogue and tiled FC1/FC2 bridge are byte-exact against their corresponding
  unfused native runtime-LoRA chains.
- **Byte-identical to stock**: the DiT fusions (Z-Image, Flux.2, Ideogram 4,
  Krea2, LTX, Wan, Fibo 2.0, H3 norm/RoPE glue) reproduce the eager ops on
  PyTorch 2.14+: native `F.rms_norm`'s reduction order and single rounding (or,
  for the no-weight norm and LayerNorm, the torch ops themselves), Kitchen's
  eager RoPE with each fp32 product rounded, and stock's attention input
  layouts. `tests/test_dit_stock_parity.py` guards the kernels.
- **Exact-or-1-ulp**: the VAE norm kernels mirror eager rounding at every
  point eager rounds; H3's D=128 cross-head convrot and optional fused SwiGLU
  use a reassociated FWHT and can move rare quantized values by one integer
  step. Images shift imperceptibly but deterministically.
- **Quantization-mode change**: H3's SwiGLU down-projection stays in the
  checkpoint's W8A8 path, while ComfyUI's generic `linear_input_act` helper
  dequantizes that seam to W8A16. The measured local error class is about 1.3%;
  `ASFP8_INT8_SWIGLU=0` restores the stock W8A16 route. The tiled MLP and LoRA
  bridges do not add further error: they are byte-exact against the selected
  native W8A8 SwiGLU/convrot chain.
- **Regime-gated**: flash41's low-precision score tiles (default; parity
  ~5e-4, `ASFP8_FA41_F32S=1` for fp32 tiles).

Patch #30 (memory accounting) changes *scheduling*, not numerics — outputs are
identical, only fewer reloads.

**October 9 publication check:** the current CPU regression suite passes
**934 tests**, with **441 GPU tests deliberately skipped**, and all **23 frontend
tests pass**. This check leaves the user's GPU/inference session untouched;
complete GPU parity, memory and workflow timing evidence is retained in the
individual benchmark reports. No new performance measurements were made for
this documentation/publishing pass.

Everything ships with parity tests against its stated reference path. The
historical full suite in the dedicated `ComfyUI-torch213-latest` environment
reported **397 passed, 19 skipped** on PyTorch 2.13.0. The Metal harnesses include a dirty-pool
test that poisons the MPS allocator with NaN pages before checking ragged
attention shapes, because parity on fresh, zeroed allocations structurally
cannot catch out-of-bounds reads.
