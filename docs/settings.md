# Settings

**ComfyUI → Settings → Apple Silicon → Attention → INT8 Metal Dense Attention**
is off by default. It applies to newly queued jobs without a restart.
The [attention guide](int8-attention.md) describes the model controls, priority
and arithmetic changes. Startup switches below continue to apply.

## Environment variables

Set startup switches before launching ComfyUI, then restart. Explicit
per-feature overrides take precedence over the automatic native defaults.
Optional workflow approximations remain independently selectable.

| Var | Default | Meaning |
|---|---|---|
| `ASFP8_SETUP_KEEP_TORCH` | 0 | installer/first-launch opt-out: `1` retains installed Torch/vision while installing pack dependencies; unchanged launches skip setup |
| `ASFP8_NATIVE` | on on macOS/MPS; otherwise unset | Master switch: enables the six native feature groups below; `0` disables automatic implication; explicit per-feature settings win; it does not apply LoRAs or approximation nodes |
| `ASFP8_FP8_EXT` | implied by native | fp8-native `_scaled_mm` kernel, validated on M5 / Metal 4.1 |
| `ASFP8_FP8_SGEMM` | implied by native | staged half×fp8 W8A16 backend |
| `ASFP8_INT8_EXT` | implied by native | int8 W8A8 kernel + fused epilogue, validated on M5 |
| `ASFP8_ATTN_ROUTER` | implied by native | per-call attention routing (flash41 / bmm / sub-quad) |
| `ASFP8_SUBQUAD_GUARD` | 1 when the router is installed | Limit the query rows in each MPS subquadratic tile to keep the batched score tensor below 2³² elements. Keeps every key. Set to 0 only for diagnosis. |
| `ASFP8_ATTN_BACKEND` | `pytorch` on stable 2.14.x or 2.15.x + M5 family (base/Pro/Max/Ultra) with native enabled; otherwise unset | selects native PyTorch MPS attention independently of custom query-cache validation; an explicitly empty value retains the earlier router; explicit backend settings win. Max default selection has unit-test coverage, not a new workflow timing claim. |
| `ASFP8_MPP_QCACHE` | on | Reuse queries within a PyTorch attention call on supported MPS devices. H3 supports up to [131,072 packed tokens](../benchmarks/m5-ultra-h3-131k.md) on the validated 2.14.0, 2.14.1 and 2.15.0 builds. Other models retain their own limits. Set to `0` to use the native PyTorch kernel. |
| `ASFP8_H3_LONG_ATTN` | on | Use the long H3 schedule for 8,192–131,072 query rows on validated PyTorch 2.14.1 and 2.15.0 builds. Set to `0` to keep query caching with the original schedule. See [scheduling details](../benchmarks/m5-ultra-h3-long-exact.md). |
| `ASFP8_H3_PREFIX_QCACHE` | on | Allow exact query caching for explicitly protected H3 rows with 2,048 or more queries and up to 131,072 keys on validated builds of 2.14.1 and 2.15.0 with MPS fast math off. Set to `0` to disable this rectangular path. |
| `ASFP8_ATTN_NA` | 1 | production independent-simdgroup flash41 kernel; `0` restores the older cooperative kernel |
| `ASFP8_DIT_EXT` | implied by native | DiT block-fusion kernels (all families) |
| `ASFP8_LANCZOS` | `auto` | On the checked PyTorch Lanczos path, keep fully opaque alpha at 1 for LA and RGBA images. `native` leaves the core unchanged. `pillow` restores v0.49.1 resizing for all supported images and masks in the current process. Restart after changing this setting. [Details](numerics.md#lanczos-resizing) |
| `ASFP8_INT8_EMBEDDING` | on | preserve already-dequantized INT8 embedding weights across CPU/MPS casts; compatibility repair independent of native kernels |
| `ASFP8_QWEN_VISION_SAFE` | 1 | bound oversized Qwen3-VL / Qwen3.5 vision basic-attention calls on MPS using query chunks; retains all pixels/keys and precision, but floating-point bytes can differ; small inputs and explicitly selected non-basic backends stay unchanged; `0` restores the unsafe original allocation behavior |
| `ASFP8_QWEN_VISION_MEMORY_MB` | 512 | scratch-memory planning budget for the vision safeguard, clamped to 64–1024 MiB and reduced under memory pressure; not a cap on total model/process memory |
| `ASFP8_QWEN3VL_DECODE` | 1 | exact native-PyTorch generation acceleration for Qwen3-VL 4B INT8 ConvRot; `0` restores the previous path; conditioning encode is unchanged |
| `ASFP8_QWEN3VL_CACHE_GIB` | 8 | temporary converted-weight cache ceiling, additionally limited to the memory that is free when generation starts (before December 4: 10% of Metal's recommended working set, which left half of the encoder uncached on a 48 GB Mac); `0` disables caching; released after generation, including errors |
| `ASFP8_QWEN3VL_HEAD` / `ASFP8_QWEN3VL_ROPE` | 1 | independently disable the exact single-token vocabulary/RoPE kernels with `0`; guarded to validated M5 Ultra / pinned PyTorch builds and supported shapes |
| `ASFP8_QWEN3VL_GROUPED_PROJ` | 1 | group Q/K/V and gate/up projections during single-token Qwen3-VL 4B generation; retains native BF16 matrix execution and replaces separate cache allocations with packed views; validated M5 Ultra/build only |
| `ASFP8_QWEN3VL_NORM_ROPE` | 1 | fuse single-token Q/K RMSNorm with the exact RoPE kernel; preserves BF16 intermediate rounding; source/build/hardware guarded; requires `ASFP8_QWEN3VL_ROPE=1` |
| `ASFP8_TEXTGEN_CACHE` | 1 | keep the floating weights ComfyUI converts from a quantized or scaled text encoder for the length of one text-generation call, for every encoder and MTP mode, in place of converting the whole model again for each token; same conversion, arithmetic, sampling and tokens; `0` restores per-token conversion (the Flux.3 prompt cache then applies to Qwen3.5-9B with MTP off, as before) |
| `ASFP8_TEXTGEN_CACHE_GIB` | automatic | ceiling for that cache. Unset, it takes about two bytes per converted parameter (17 GiB for Qwen3.5-9B) when that much is free after an OS reserve of max(6 GiB, 10% of RAM); ComfyUI is asked to unload an idle model first if needed. Layers that do not fit convert per token. `0` disables the cache |
| `ASFP8_TEXTGEN_DIRECT` | 1 | generate text straight from the INT8 ConvRot or 4-bit weights instead of a converted BF16 copy, with the bytes of the converted path: one-token products read half or a quarter of the memory traffic and nothing is kept in memory for them. Used per layer only after it reproduced `F.linear`, and per machine only after a self-test on products that are pure rounding error; `0` restores the converted-weight cache for every encoder |
| `ASFP8_TEXTGEN_DIRECT_BLOCK` | 1 | run a one-token step of a Qwen3, Qwen3-VL or Qwen3.5 layer as fused kernels (nine dispatches instead of about 33 for Qwen3); also for BF16 and FP8 checkpoints. Checked against ComfyUI's own layer once per shape and length range; `0` keeps ComfyUI's layer code |
| `ASFP8_TEXTGEN_DIRECT_ROWS` | auto | steps with 2 to 8 rows (multi-token prediction). `auto` multiplies by a converted copy when one fits in free memory, which is faster, and reads the quantized weights when it does not; `1` never makes the copy (Qwen3.8-27B: 38 instead of 91 GiB, 6–8% slower); `0` always converts |
| `ASFP8_TEXTGEN_TRIM` | auto | return PyTorch's idle Metal buffers to macOS after the conversions and after generation. `auto` does it only when available memory is under max(16 GiB, 15% of RAM); `1` always; `0` never |
| `ASFP8_OVERRIDE_DENSE` | 1 | when a node installs an attention override (ComfyUI's `BlockSparseAttention`, for example) and that override declines a call, give it this pack's dense attention as the fallback in place of ComfyUI's startup default; on a Mac the sparse kernels are CUDA-only, so every call is declined. `0` restores the stock fallback |
| `ASFP8_QWEN35_DECODE` | 1 | run Qwen3.5's gated-delta decode step (MOSS, H3 Image and Flux.3 prompt enhancers) on the live token slots only, with byte-identical state and output across the tested 8-slot and 16-slot buffers. `0` restores the stand-in |
| `ASFP8_QWEN35_DECODE_KERNEL` | 1 | use Metal for the convolution and delta update. For 9–16 rows PyTorch reduces Q and K separately and finishes the RMS norm and gate. The kernels must match the PyTorch path on this machine in a 20-step self-test including a full-width call. `0` keeps the PyTorch live-slot path |
| `ASFP8_QWEN35_DECODE_CHECK` | 0 | `1` compares the host control vector with the device copy on every decode call and raises on a difference; slow, for validation |
| `ASFP8_DELTA_RULE` | 1 | run the two loops of Qwen3.5's chunked gated-delta rule (prompt processing of every Qwen3.5 encoder, the ACE Music Flash DiT and text towers) as one Metal kernel each, 3× faster per layer with the same bytes; sequences under four 64-token chunks keep PyTorch's loops; `0` restores them everywhere |
| `ASFP8_ACE_FAST` | 1 | ACE Music Flash: give "Generate Music" the prepared-weight scope that text generation has, run each token as fused kernels, and fuse the audio decoder's activation; `0` disables all three |
| `ASFP8_ACE_STEP` | 1 | `0` keeps ComfyUI's own per-token step (about half the speed, same tokens) |
| `ASFP8_ACE_SNAKE` | 1 | `0` keeps the five separate activation operations of the ACE audio decoder |
| `ASFP8_DISABLE_MLX_TEXTGEN` | 0 | `1` uses native PyTorch for text-only generation instead of the existing optional MLX route; image-containing requests already use PyTorch |
| `ASFP8_QWEN21_FAST` | on (under DIT_EXT) | exact Qwen-Image 2.1 fusions on the pinned validated M5 Ultra / PyTorch 2.14.0 and 2.14.1 builds; `0` retains the encoder fix and generic native paths |
| `ASFP8_H3_HYBRID_DENSE` | `v3` | kernel for SOL Metal hybrid's protected layers: `v3` (Dense Metal) or `v1` (the original dense INT8 kernel, byte-identical to earlier hybrid output). Changes output, not speed. |
| `ASFP8_INT8_ATTN_MIN_TOKENS` | 4096 or 8192 | Minimum query and key count for automatic INT8. Defaults to 4096 for head widths 128 and 256, 5632 for MOSS tile32, and 8192 for width 64. The explicit `dense_metal` and `dense_metal_v2` backends check keys only and default to 8192. An override applies to all these cutoffs with a floor of 1024. |
| `ASFP8_SOL_LAYOUT` | `head_major` | optional SOL physical layout; `legacy` selects the prior wrapper/shaders for diagnosis. New layout preserves prior SOL output bytes, not exact-native attention bytes; restart after changing it |
| `ASFP8_YUE2_FAST` | on | exact phase-local cast-weight reuse, guarded vocabulary projection and single-token BF16 RoPE for the MPS YuE2 encoder; scoped acoustic attention under the existing PyTorch query-cache route; `0` restores the preceding YuE2 paths |
| `ASFP8_YUE2_WEIGHT_CACHE` / `ASFP8_YUE2_VOCAB_HEAD` / `ASFP8_YUE2_ATTN` / `ASFP8_YUE2_ROPE` | on | independent YuE2 switches; exact against the existing GPU stack |
| `ASFP8_YUE2_CACHE_GIB` / `ASFP8_YUE2_VERBOSE` | 8 / off | temporary weight-cache cap (also limited by device memory/headroom) / optional phase counters; cache size 0 disables storage |
| `ASFP8_QWEN21_ROPE` / `ASFP8_QWEN21_MODULATE` / `ASFP8_QWEN21_RESIDUAL` | on (under QWEN21_FAST) | independent switches for Q/K RMSNorm + RoPE, modulation, and gated residual fusions |
| `ASFP8_SDXL_GEGLU` | on (under DIT_EXT) | exact FP16 GELU + multiplication fusion for SDXL on PyTorch 2.14 MPS; `0` restores eager GEGLU |
| `ASFP8_CONV3D` | implied by native | conv3d → sliced conv2d + Wan VAE fast path |
| `ASFP8_FLUX_FAST` / `KREA2_FAST` / `LTX_FAST` / `WAN_FAST` / `WAN_VAE_FAST` / `IDEOGRAM_FAST` / `MINIMAX_FAST` | on (under DIT_EXT/CONV3D) | per-architecture kill switches |
| `ASFP8_KREA2_GLUE` | on | exact Krea2 normalization/modulation, residual, SwiGLU and attention-layout fusions; guarded to M5 Ultra / PyTorch 2.13–2.14 under KREA2_FAST |
| `ASFP8_KREA2_ROWS` | 1 | the same normalization/modulation and residual fusions for batches and for edit mode (reference tokens modulated at timestep zero); `0` keeps ComfyUI's block for those |
| `ASFP8_KREA2_GEMM_TILE` | 1 | exact M5 Ultra BF16 columnwise INT8 output tile for 1MP Krea2 shapes (M=4096…4352, K=6144, N=1536/6144); 0 restores the previous schedule |
| `ASFP8_IDEOGRAM_ATTN_TILE` | shared | exact D=256 attention for Ideogram 4 / 4.6: two SIMD groups own 128 output channels each and share one softmax (28% less time per call than two separate passes, 2,048 to 16,000 tokens). `1` runs the two separate passes (default until December 15, 2026), `0` PyTorch's full-width output tile; same bytes in all three |
| `ASFP8_IDEOGRAM_GEMM_TILE` | 1 | exact M5 Ultra projection-specific INT8 scheduling for 1MP Ideogram shapes; 0 restores the previous schedule |
| `ASFP8_KREA2_ATTN_SCHEDULE` | on | exact synchronized Morton attention schedule for M5 Ultra BF16 Krea2, B=1, 48Q/12KV, D=128, 8192–12287 tokens; other geometries keep their existing schedule |
| `ASFP8_KREA2_FFN_PAIR` | 1 | exact Krea2 INT8 ConvRot gate/up projection pair with a direct SwiGLU store (same quantization, INT32 accumulation and BF16 rounding); 0 restores separate projections |
| `ASFP8_KREA2_TILE32` | 1 | exact 32-row query tiles for floating-weight Krea2 attention at 6,144–14,336 tokens |
| `ASFP8_MINIMAX_ATTN` / `ASFP8_MINIMAX_BLOCK` | 1 | MiniMax direct QKV/attention-output layout and segmented block-glue fusions |
| `ASFP8_MINIMAX_GRAPH` | 1 | exact guarded H3 final-layer graph rewrite (target RMSNorm + modulation + fp32 casts) |
| `ASFP8_MINIMAX_VAE_FAST` | 1 (under DIT_EXT) | FP16 H3 video-decoder QK normalization/RoPE/layout and elementwise kernels; `0` restores core forwards |
| `ASFP8_MINIMAX_VAE_SWIGLU` / `ASFP8_MINIMAX_VAE_MERGE` | 1 | per-feature switches for exact FP16 SwiGLU and attention-output merge/sanitization |
| `ASFP8_MINIMAX_RELAXED` | 0 (off) | explicit experimental H3 kernel preset; independent of `ASFP8_NATIVE`; per-feature settings override it; restart to change |
| `ASFP8_MINIMAX_ATTN_MODE` | exact (tuned under RELAXED) | `exact`, original relaxed `tail`, or `tuned`; the relaxed preset supplies its selected mode when unset; long H3 only, workflow attention overrides take precedence |
| `ASFP8_MINIMAX_VAE_DENSE_ATTENTION` | 0 (1 under RELAXED) | optional non-bit-exact dense FP16 H3 VAE attention; requires native VAE/Metal attention; independent of sampling |
| `ASFP8_MINIMAX_VAE_ATTN_TUNING` | 0 (1 under RELAXED) | tuned batch-dependent tiles within optional dense VAE attention; `0` retains the original dense kernel settings |
| `ASFP8_MINIMAX_VAE_QKV` | 0 (1 under RELAXED) | FP16 QKV projection with FP32 accumulation and fused normalization/RoPE/layout; `0` retains the existing GEMM; independent of dense attention |
| `ASFP8_MINIMAX_VAE_INT8` | 1 (under native INT8/VAE kernels) | native W8A8 for an explicitly loaded H3 INT8 ConvRot VAE; `0` restores the prior weight-only MPS decoder; FP16 VAE and sampler unchanged |
| `ASFP8_INT8_QKV_SCATTER` | 1 | exact H3 INT8 QKV epilogue directly to three attention-layout tensors; `0` restores the full fused-QKV buffer |
| `ASFP8_INT8_QKV_NORM_ROPE` | 1 | exact D=128 H3 INT8 projection + optional standard runtime-LoRA delta + Q/K RMSNorm + partial-RoPE epilogue |
| `ASFP8_MINIMAX_CROSS_BLOCK` | 1 | exact MLP-gate → next-attention-AdaLN carry when no workflow block replacement is active |
| `ASFP8_INT8_ACT_CACHE` | 1 | one-slot reuse of identical rotate + row-quant inputs shared by projection groups |
| `ASFP8_INT8_LONG_SCHEDULE` / `ASFP8_INT8_LONG_QKV_TAIL` | 1 | exact long-M INT8 schedule / exact QKV suffix dispatch (active only at M≥8192) |
| `ASFP8_INT8_OPROJ_FUSE` | 1 | fused o-proj pre-pass: `1` exact D=256 rotation or full cross-head FWHT for D<256, `2` always full FWHT, `0` off |
| `ASFP8_INT8_SWIGLU` | 1 | keep H3's SwiGLU down-projection in native W8A8; `0` restores ComfyUI's stock dequantized W8A16 seam |
| `ASFP8_INT8_SWIGLU_ROT` | 1 | fuse SwiGLU + convrot before H3's INT8 FC2 (rare ±1 quantized-byte drift from FWHT reassociation) |
| `ASFP8_TRELLIS2_FAST` | 1 | Trellis 2 / Pixal3D route on MPS (multi-view stride fix, exact query-cached self-attention, stock INT8 and DINOv3 attention); `0` restores stock behaviour, including the multi-view crash |
| `ASFP8_TRELLIS2_INT8` | 0 | `1` keeps the pack's W8A8 INT8 kernel inside the Trellis 2 sampler (about 3 s faster on the small stages; changes bytes) |
| `ASFP8_TRELLIS2_ATTN` | 1 | `0` keeps native SDPA for Trellis 2 self-attention instead of the exact query-cached kernel |
| `ASFP8_DIRECT3D_FAST` | 1 | Direct3D-V3 route on MPS (exact query-cached window and cross attention, one-pass RoPE, PyTorch attention for the DINOv3 encode, stock INT8); `0` restores the pack's general routes |
| `ASFP8_DIRECT3D_INT8` | 0 | `1` keeps the pack's W8A8 INT8 kernel inside the Direct3D-V3 sampler (slower here: 93 against 76 s for the 1536 stage; changes bytes) |
| `ASFP8_DIRECT3D_ATTN` | 1 | `0` keeps native SDPA for Direct3D-V3 attention instead of the exact query-cached kernel |
| `ASFP8_DIRECT3D_ROPE` | 1 | `0` keeps Kitchen's eager RoPE chain in Direct3D-V3 instead of the one-pass Metal kernel (same bytes) |
| `ASFP8_DIRECT3D_WINDOWS` | 1 | move Direct3D-V3's rows between token and window order with one Metal copy each way; `0` keeps the index operations (same bytes) |
| `ASFP8_DIRECT3D_DINO` | 1 | `0` sends Direct3D-V3's fp32 DINOv3 encode through the attention router again (changes bytes from 4,096 tokens, not faster) |
| `ASFP8_PAN2_VSA2` | 1 | FastPan2: run the VSA2 sparse attention that ComfyUI's `Model Sparse Attention` node (method `vsa`) asks for on Metal. ComfyUI's own kernels for it are CUDA-only, so without this the node leaves every block on dense attention. `0` restores that dense fallback (bytes differ between the two: sparse is what the model is trained with) |
| `ASFP8_PAN2_FAST` | 1 | FastPan2 exact glue (one-pass q/k RMSNorm + RoPE); `0` restores ComfyUI's functions |
| `ASFP8_PAN2_ROPE` | 1 | `0` keeps Kitchen's eager q/k RMSNorm and RoPE in FastPan2 (same bytes) |
| `ASFP8_MESH_BAKE` | 1 | Metal kernels for the mesh bake nodes' BVH ray casts, UV rasterizer and nearest-voxel search, and for the closest-point search of the Direct3D-V3 nodes (same results as ComfyUI's torch loops); `0` restores the loops |
| `ASFP8_BINCOUNT_CPU` | 1 | unweighted `torch.bincount` on MPS tensors runs on the CPU (exact; MPS is ~4 µs per element); `0` restores PyTorch's path |
| `ASFP8_RELAYVSR_FAST` | 1 | RelayVSR route (nightly `fca60fe7`+); `0` restores the stock window attention and INT8 behaviour |
| `ASFP8_RELAYVSR_INT8` | 0 | `1` keeps the pack's W8A8 INT8 kernel in RelayVSR's keyframe DiT (slower there; changes bytes); default keeps ComfyUI's W8A16 path |
| `ASFP8_RELAYVSR_WINDOW` | 1 | `0` runs Kitchen's per-tile window-attention loop instead of the cached batched tiles |
| `ASFP8_RELAYVSR_MPP` | 1 | `0` keeps native SDPA for the batched tiles instead of the MPP kernel with block skipping (M5+) |
| `ASFP8_RELAYVSR_BITMASK` | 1 | `0` passes the byte mask instead of the bit-packed mask; the DiT's clamped windows then return to Kitchen's loop |
| `ASFP8_INT8_PLAIN_LIA` | 1 | ComfyUI `fca60fe7`+: keep `gate_up_proj(x)` (and its INT8 kernel route) for Llama's merged gate/up projection without a pre-norm; `0` uses upstream's `linear_input_act(…, None)` (YuE2 DiT about 3× slower on MPS, same bytes) |
| `ASFP8_INT8_DIRECT_LIA` | 1 | `linear_input_act(layer, x, "gelu_tanh")` (the feed-forward's second layer in FastPan2, LTX and Wan) calls `layer(gelu(x))` directly when the INT8 kernel runs the layer; `0` goes through ComfyUI's quantized branch first, which casts the weight on every call and then reaches the same line (same bytes, FastPan2 15% slower per step) |
| `ASFP8_INT8_GELU` | 1 | apply the GELU between the two INT8 layers of a feed-forward (FastPan2, LTX, Wan) inside the first layer's kernel, from a table PyTorch fills over all BF16 values; same bytes, one pass over the expanded activations less; `0` runs PyTorch's GELU |
| `ASFP8_NVFP4_MPS` | 1 | decode NVFP4 weights in one Metal pass instead of on the CPU; same bytes (Gemma 3 12B FP4: 4.6 → 1.45 s per prompt); `0` restores the CPU |
| `ASFP8_INT8_MLP_BRIDGE` | 1 | tiled H3 FC1 → SwiGLU/convrot/premax quant → FC2 bridge; exact relative to the native SwiGLU/convrot route, `0` restores its materialized tensors |
| `ASFP8_INT8_MLP_LORA_TILE_ROWS` | 2048 | row scratch size for the exact standard-LoRA H3 FC1/SwiGLU/FC2 bridge; minimum/alignment 128 |
| `ASFP8_MINIMAX_VAE_OVERLAP` | unset (reference 64) | approximate H3 video-VAE tile overlap; 32 is the tested faster setting |
| `ASFP8_MINIMAX_VAE_DECODE_BATCH` | 1 (off) | exact experimental tile batching; slower in the real 124-frame test, with peak decoder memory scaling by batch |
| `ASFP8_SOL_EXT` | 1 | set `0` to force-disable the Sol sparse-attention Metal kernel (the H3 sparse node then refuses to apply) |
| `ASFP8_SOL_ROUTER` | `diag64` | set `legacy_empirical` to route H3 sparse attention with the **rejected** 32-row-tile router (proxy-row mean/variance threshold), for diagnostics only. `tau` is not comparable between the two |
| `ASFP8_MINIMAX_VAE_TILE_SIZE` | unset (reference 256) | experimental H3 video-VAE tile size (multiple of 16) |
| `ASFP8_AUTOFIX` | on | self-heal JIT prerequisites at boot (install ninja, restore stripped torch headers) |
| `ASFP8_WAN_EXACT` | on | Wan 14B exact FP16 INT8 output fusion and batched attention query caching on the validated M5 Ultra / PyTorch 2.14 build; `0` restores the preceding native paths |
| `ASFP8_WAN_FP16_GEMM` / `ASFP8_WAN_ATTN` | on | independent switches for the Wan FP16 projection epilogue and exact attention optimization, under WAN_EXACT |
| `ASFP8_WAN_CROSS_ATTN` | on | also use the exact Wan query-cache/layout kernel for 512-token text cross-attention; `0` keeps only its self-attention extension |
| `ASFP8_WAN_VAE_CHUNK` | 16 | Wan VAE frames per causal pass (even, 2–32; lower caps decode memory peak) |
| `ASFP8_WAN_VAE_RMS_FINE` | 1 | Wan VAE channel RMS_norm with one spatial value per GPU thread (same bytes, 1.3–29× faster per call than the 32-per-thread kernel at the Wan 2.1 and 2.2 decoder shapes); `0` uses the earlier kernel |
| `ASFP8_FREE_MEM` | on | MPS free-memory accounting fix (patch #30) |
| `ASFP8_VAE_SLICE_FIX` | on | VAE slice_attention INT_MAX cap (patch #31) |
| `ASFP8_SEEDVR2_VAE_SYNC` | on | wait between SeedVR2 VAE spatial tiles and bound pending video residual blocks on MPS; scheduling-only protection remains enabled independently of native/relaxed flags |
| `ASFP8_SEEDVR2_VAE_VIDEO_SYNC` | on | include bounded residual-block waits inside SeedVR2 video tiles; setting 0 restores the previous spatial-only schedule and its video memory growth |
| `ASFP8_SEEDVR2_VAE_BLOCK_BATCH` | 4 on reviewed 2.14.1/M5 Ultra/current-core FP16 video; otherwise 1 | cap pending residual blocks at 1–4 while retaining every spatial-tile fence; early fences at 2 GiB driver growth or 40 GiB total (an early-fence threshold, not a hard allocation cap); `1` restores every-block waits, invalid values use 1, FAST=0 retains 1 |
| `ASFP8_SEEDVR2_LOADER` | on | supply official missing conditioning for raw original SeedVR2 7B checkpoints on macOS; existing conditioning and weights are preserved |
| `ASFP8_SEEDVR2_FAST` | on | SeedVR2 exact performance additions; native sampling/SiLU kernels require `ASFP8_DIT_EXT=1` (implied by `ASFP8_NATIVE=1`); `0` at startup retains the memory/error safeguards |
| `ASFP8_SEEDVR2_ATTN_FIX` | on | pack MPS attention windows into bounded buffers to avoid oversized-backing-storage `INT_MAX` failures; independent of the native kernel flag |
| `ASFP8_SEEDVR2_ATTN_BATCH` | 8 with native/FAST, otherwise 1 | maximum equal-size windows per call, clamped to 1–16; small safe images keep the original loop |
| `ASFP8_SEEDVR2_VAE_PACK` | on | reuse folded convolution weights within a tiled SeedVR2 VAE call; requires FAST and VAE_SYNC wrappers |
| `ASFP8_SEEDVR2_VAE_SILU` | on | native FP16 single-frame SiLU + causal padding + channel packing, retaining MPS Conv2D |
| `ASFP8_SEEDVR2_MOD` / `ASFP8_SEEDVR2_RMS` / `ASFP8_SEEDVR2_ROPE` | on | independent native SeedVR2 BF16 sampling fusions; RMS retains PyTorch's existing mean/rsqrt reduction |
| `ASFP8_SEEDVR2_VAE_GN_SPLIT` | on for the reviewed 2.14.1/M5 Ultra/current-core path | exact two-dispatch FP16 GroupNorm + SiLU + causal folding in image VAE residual blocks; preserves intermediate rounding, existing convolutions and memory fences; `0` restores the preceding exact implementation |
| `ASFP8_SEEDVR2_VAE_GN` | off | experimental exact GroupNorm + SiLU + packing on tested PyTorch 2.13; whole-decoder timing was neutral, so it is not enabled by default |
| `ASFP8_FREE_INTERLEAVE` | on | drain the MPS pool between models on explicit free-all requests |
| `ASFP8_MPS_RESERVE_GB` | max(16, 15%) | OS memory reserve held back from comfy's estimate |
| `ASFP8_TE_MPS_MAX_GB` | max(16, 30% of RAM) | largest text encoder (GiB of stored weights) moved to the GPU. A larger one keeps ComfyUI's CPU placement, where its weights are memory-mapped and cost no swap; `0` removes the limit |
| `ASFP8_FA41_F32S` | off | fp32 score tiles in flash41 |
| `ASFP8_FP8_EXT_MIN_DIM` | 8192 | fp8 kernel size gate |
| `ASFP8_FP8_NATIVE_CAST` | 1 | PyTorch 2.15+: decode e4m3fn weights with the native MPS cast after a one-time all-codes bit check (BF16/FP32 targets; FP16 and e5m2 keep the LUT). `0` restores the LUT decode |
| `ASFP8_ENABLE_ONLY` / `ASFP8_DISABLE` | — | bisection: install only / all except these patch modules |
| `ASFP8_ATTN_DEBUG` / `ASFP8_EXEC_TRACE` / `ASFP8_PROFILE` | off | route logging / per-node timing / profiling (stderr) |
| `ASFP8_EXEC_TRACE_SYNC` | off | with EXEC_TRACE: time the GPU tail drain after the sampler loop (splits real overhead from queued GPU work) |
| `APPLESILICON_FP8_PSUTIL` | auto | psutil fix: `auto` / `off` / `force` |
| `MTLFLASHATTN_SDPA*` | — | patch #5 gates (see mtlflashattn docs) |

## Flux.3 (ComfyUI v0.41.2)

See [Flux.3 controls and memory budgets](flux3.md). `ASFP8_FLUX3_FAST=0`
disables the new paths; sampling cache, prompt cache, RoPE and SwiGLU have
independent switches. Enabled automatically only on the reviewed M5 Ultra /
PyTorch 2.14.1 / Comfy Kitchen 0.2.37 stack.

## Vision preprocessing (ComfyUI v0.41.2)

- `ASFP8_PREPROCESSORS=0`: disable SDPose feature-only execution, DA3 camera-head compatibility and optional mono batching. Default enabled on MPS, with tested-source guards.
- `ASFP8_SDPOSE_FEATURE_ONLY=0`: keep the original complete SDPose U-Net evaluation. Default enabled; tested keypoints/confidences/rendered maps are unchanged.
- `ASFP8_DA3_BATCH=2`: experimental two-frame FP16 mono depth inference. Default **1**; values are capped at two. Output rounding can change, including visible normalization/sky-threshold differences. Not a temporal-consistency mode. Resolution and available-memory guards retain the single-frame path when unsuitable.

The Base multi-view camera fix preserves intended FP32 head computation. It does
not split long clips automatically. Start joint-frame tests with a short window.
[Measurements and numerical limits](../benchmarks/m5-ultra-vision-preprocessors.md).

## Fibo 2.0 (core `7a283320`)

`ASFP8_FIBO2_FAST=0` disables the exact Fibo route. Joined CFG rows, fused
norm/modulation/residual and tile32 attention have independent switches
(`ASFP8_FIBO2_CFG_JOIN`, `ASFP8_FIBO2_GLUE`, `ASFP8_FIBO2_ATTN`). Output is
byte-identical to the preceding pack. Reviewed M5 Ultra / PyTorch 2.14.1 and
the matching Fibo source are required. See [Fibo 2.0 controls](fibo2.md).

## MOSS-Image (nightly `c06bf5f5`)

`ASFP8_MOSS_FAST=0` disables the new MOSS paths. SiTU, RoPE, modulation,
query reuse, text/position reuse and prepared-weight caching have independent
switches. The cache uses approximately 1.97 GiB on the tested workflows and
is cleared after sampling. See [MOSS settings and exactness](moss-image.md).
Reviewed M5 Ultra / PyTorch 2.14.1 and matching ComfyUI/Kitchen sources are required.
