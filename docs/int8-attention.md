# INT8 Metal Dense Attention on M5

**Every query still attends to every key.** INT8 changes the arithmetic.
It can change details, lettering, sound and motion even with a fixed seed.
It works independently of the checkpoint's weight precision.

## Set a default or choose one model

Open **Settings → Apple Silicon → Attention → INT8 Metal Dense Attention**.
It starts **off**. After installation, changing it takes effect on the next
queued prompt. Each ComfyUI user has a separate preference. Jobs already in the
queue keep their choice. The server applies the preference to the submitted
MODEL links, including API prompts, without editing the saved workflow. An
explicitly selected workflow mode is the portable way to share a choice.

| Control | Follow setting | Enable on one model | Opt out |
|---|---|---|---|
| Attention Backend (Apple Silicon) | `automatic/current` | `dense_metal_auto` | `standard_apple` |
| Wan Acceleration · Simple | Use ComfyUI setting | Dense Metal · INT8 | Standard Apple |
| H3 Acceleration · Simple | Use ComfyUI setting | Choose an H3 Dense Metal recipe | Off |

Place the control on the MODEL link before the guider or sampler. Connect the
same model to any scheduler that takes a model. An existing H3 **Off** choice
remains an opt-out. H3 recipes, including SOL and Spark, retain their own
protected steps and layers. A node that provides its own attention override
takes priority over this automatic setting.

## What runs automatically

The switch requests the tiled v3 kernel for unmasked, non-causal BF16 or
FP16 attention on a supported M5 GPU. Both lengths must reach 4,096 tokens
for head widths 128 and 256, or 8,192 for width 64. MOSS keeps its
optimized 32-row kernel below 5,632 tokens. Each length is capped
at 262,144. Grouped query attention reuses the actual KV heads. A long
video sequence can qualify while its audio and short text calls stay on the
usual path. Unsupported shapes, training, explicit FP32 requests, insufficient
workspace and calls requiring a mask or log-sum-exp keep their original path.
Models that use private samplers or bypass the MODEL and attention hooks need
separate support.

Look for **INT8 Metal Dense Attention active** in the ComfyUI log after
sampling starts. The message includes the query and KV head counts and head
width. It confirms an actual dispatch. A cached result can skip sampling.
See the [M5 Ultra measurements](../benchmarks/m5-ultra-dense-default.md).

## Explicit long-sequence modes

| Place | Choice | Scope |
|---|---|---|
| **Attention Backend (Apple Silicon)** node | `dense_metal` (v3, recommended; formerly `int8_dense_accurate`) or `dense_metal_v2` (formerly `int8_dense_approximate`) | Any model whose attention runs through ComfyUI's optimized attention: H3, Wan, LTX and others. Eligible calls only (below); everything else uses the Apple router. |
| **H3 Acceleration · Simple → Attention acceleration** | `Dense Metal · protected` / `· balanced` / `· full experimental` (the v3 kernel) | MiniMax H3 with its own step and layer guards. Text/audio prefix queries are recomputed exactly. |
| **H3 Apple Silicon Acceleration** (advanced) | sparse backend `dense_int8_v3` or `dense_int8_v2` | Custom H3 windows/layers. |

With **dense_metal** or **dense_metal_v2** on a model with H3 sparse attention,
sparse remains outermost and every call it declines, including protected steps
and layers, uses the selected INT8 backend. Use the H3 presets when you want
exact protected steps.

The two explicit backend modes require M5, BF16/FP16, head dimension 128, no mask, equal Q/K/V
heads, at least `ASFP8_INT8_ATTN_MIN_TOKENS` keys (default 8192; shorter calls
measured no faster), and at most 262,144 keys for Dense Metal (v3) or 65,536 for
`dense_metal_v2`. v2 accumulates P·V in INT32 across every key tile, so longer
sequences could overflow; v3 merges each 64-key tile into FP32 and has no such
bound. Query and key lengths may differ.
Inputs and outputs keep ComfyUI's strided layouts without copies.

## How it works

**v3 (accurate, Kitchen numerics)**: Q and K get a randomized orthonormal
Hadamard rotation before INT8, and probabilities are quantized to 255 levels
against each 64-key tile's own maximum, then merged into FP32 accumulators with
deferred rescaling. Error stays flat with sequence length (about 0.010 on real
H3 activations) for roughly 8% more attention time than v2.

**v2 (fast)**:

- Q: INT8 with one scale per 16 rows. K: midrange-centered per channel (softmax
  invariant), INT8 with one scale per 64 keys. V: mean-centered, one INT8 scale
  per channel.
- Probabilities use 255 levels (stored as P−128) against the running row
  maximum. The P−128 offset is restored from prefix sums of V.
- PV accumulates in INT32 across all key tiles; accumulators are rescaled in
  place only for rows whose maximum rose. There is no per-tile float epilogue.
- Padded keys score exactly zero and carry zero V; their normalizer mass is
  removed once at the end, so the inner loop has no tail mask.

Hardware counters show INT8 running at 2× BF16 on M5 Ultra's neural
accelerators. The kernel currently reaches about 60% of that matrix-unit floor;
the remainder is issue/ALU work around 16-row matrix operations.
[Profiling data](../benchmarks/m5-ultra-int8-attention.md).

## Measured results (M5 Ultra 80-core, PyTorch 2.14.1)

See the [benchmark report](../benchmarks/m5-ultra-int8-attention.md) for
operator timings across model shapes, real-activation errors, complete H3
workflows and visual comparisons.

## Limits

- Approximate: video detail, composition, motion and audio can change, more so
  in full (every step/layer) modes. Compare against exact with a fixed seed.
  Protected (first 4 and last 2 of 20 steps exact) stays closest; balanced
  (first 2 and last 1) is in between. Which steps are exact matters more than
  which layers ([calibration](../benchmarks/m5-ultra-int8-attention.md#coverage-recipes-balanced-calibrated-layers-reference-rows)).
- Short sequences (image models around 4k tokens) gain nothing.
- Masked, GQA, non-128 head dimension and CPU calls are delegated unchanged.
- M1–M4 are not supported by this kernel.
