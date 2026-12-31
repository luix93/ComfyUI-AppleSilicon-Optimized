# MAGI-2 Metal options for the M5 Ultra

The optional **MAGI-2 Metal options (M5)** node goes between Block Swap and the model loader. All options can change the video, speech and sound. Turn off all switches and set reuse to **Off** to restore the standard PyTorch BF16 path. Video tiles require INT8 attention. All other options can be combined independently.

| Option | Work changed | What stays the same |
|---|---|---|
| int8_attention | Uses INT8 attention products | With video tiles off, every valid query attends to every key with a learned sink |
| int8_experts | Quantizes activations after rotation in the two routed expert projections | Same INT4 files and eight expert choices per routing head |
| int8_linear | Uses INT8 products for larger dense projections | The split projection feeding the expert router keeps its BF16 inputs |
| video_tiles | Ranks and summarizes [spatial blocks](tiles/README.md) in video self-attention | All layers and modalities remain active when reuse is off |
| tile_percent | Sets the share of eligible video tiles evaluated in full, from 10% to 100% | Only applies if video tiles are enabled |
| temporal_tiles | After the first frame, group multiple latent frames to cover more video rows | Optional with video tiles enabled. Audio, text and uncovered rows stay dense |
| reuse | Reuses the middle 36 layers on selected steps | All sampler times, full spatial grid, first and last two layers of every pass |

The selector is registered separately from the [streaming wrapper](../ComfyUI-MAGI2Wrapper). It supplies callbacks on a copy of the input block-swap settings. These are part of the loader cache key. Other graphs keep their own settings. The node does not replace PyTorch functions globally. The shaders compile on first use.

## Dense attention

- The wrapper passes only valid tokens and restores zeros after the valid prefix. The kernel expects one BF16 sequence with unit channel stride and 128 channels per head. The 64 MAGI-2 query heads share eight K/V heads. Each query head reads the corresponding K/V group directly.
- K is centered on the midpoint of each channel's extrema. Q and centered K use a common signed Hadamard rotation. They are quantized per 16 query rows and per 64 key rows. V is centered on its mean with a scale per channel.
- For each row the zero-value attention sink logit becomes `sink − dot(Q, K_center) / sqrt(128)` before conversion to base 2. This applies the same translation to the sink as to the real logits. Padded keys are masked before the tile maximum.
- Each full or partial tile uses its own maximum to round probabilities to 255 levels. An INT8 offset and a precomputed sum of quantized V implement the probability product. Partial outputs and row sums are merged in FP32.
- A 16-query group uses all 128 channels to build each 64-key score tile, then applies the probabilities to two sets of 64 value channels. The [shared Metal helper](magi2_kv.metal) stores K and V in 512-byte fragments during quantization. It multiplies 16 × 32 × 16 integer blocks and produces the original INT32 shape before softmax or the output update. Weighted summaries use the same order. No extra copy or key/value-head expansion is required. The helper is included by the Python loader when compiling both attention kernels.
- The direct placement tests check all output words against the previous layout, including partial tiles and repeated key heads. The kernel tests also force a different single winning key in two groups and check the returned channels at fragment boundaries. Probability rounding, traversal order and sink accounting stay the same.
- The effective sink contributes only to the denominator. The mean of V is added back in proportion to the probability mass assigned to real keys. A very large positive sink difference is clamped at 110 base-2 units to keep the arithmetic finite.

## Expert projections

The [grouped expert shader](magi2_expert.metal) expands each signed INT4 coefficient exactly to a signed byte for the currently active expert batch. It then quantizes each rotated activation row symmetrically to 127 levels per sign. The sorted rows from each expert share a tile map. Independent output masks handle short groups, empty groups and row tails. INT8 products accumulate in INT32. A single FP32 multiplication by the combined row and weight scales precedes BF16 output rounding. Both activation quantization and moving the scale past the product alter the arithmetic relative to BF16 expert projections.

The expanded buffer uses the order in which the M5 matrix units read 16 × 16 fragments. Two consecutive fragments along the reduction dimension share a 512-byte block. Each SIMD lane reads two sets of four signed coefficients in one load. The expansion check independently reverses this layout on the CPU and checks every coefficient. Use the paired Python and Metal files together. No checkpoint or retained weight is converted in place. Dense INT8 linear products share this expansion. See the layout comparison and the paired runs on real weights.

The INT8 activation buffers also use this order for the 128-row non-barrier kernels. The quantizer writes bytes directly into lane order and preserves the original scales. The indexed expert path uses a 128-row slot for each entry of the expert tile table. This lets two neighboring experts end and begin inside a 16-row fragment without sharing the same temporary storage. Invalid rows are excluded from output. Token indices, results, scales and the BF16 path keep their existing layouts. The activation tests undo the ordering on the CPU and compare the codes and FP32 scales with the unpacked path, including zeros and partial tiles. See the projection sweep and the routed comparison.

In the INT8 expert option, paired fragments compute corresponding gate and linear channels. The kernel rounds both products before applying clamped SwiGLU, writing only 2,048 BF16 values instead of 4,096 per routed row. A second kernel applies the four 4-way stages of the 256-channel orthogonal rotation and the second quantization. It rounds gate outputs and rotated channels to BF16, using a factored sum for the rotation. The factored order can change a few codes near a rounding boundary. The BF16 path continues to use the original rotation matrix. On supported layouts a second kernel gathers the rotated input and computes its per-row INT8 scale in router order. The down projection writes directly into the sorted contribution buffer. The paired activation reads the rounded BF16 gate as a 16-bit index into a 256 KiB FP32 table. All entries use the previous Metal sigmoid expression, with the original upper clamp. The table contains no prompt or weight data. Four outputs are stored together after the paired product. See the finite gate checks and full routed-layer tests. This permits 65,536 routed rows per batch under the standard 2,048-token setting. The largest temporary activation then uses 256 MiB. The paired activation test compared three full routed layers on identical random inputs and found no changes in any BF16 output words. The indexed test found identical words for the old and new staging in this INT8 path at 457, 15,361 and 30,865 rows.

The current kernels skip only out-of-range work in the partial tile at the end of each expert. The barriers remain uniform. A specialized 2,048-to-512 output product uses the same arithmetic. The live layer comparison includes the general and specialized candidates.

## Dense projections

The optional projection switch uses the same INT8 products on the large INT4 attention, feed-forward and merge projections. The routing split projection stays BF16 to limit changes to expert selection. Small separate modality-specific matrices retain their normal precision for short audio and text inputs. We expand the current weight matrix once, work in bounded token chunks, then release it. This switch also changes the arithmetic.

For this 256 GiB Mac, **token_chunk** on Block Swap can be set to **8192** with INT8 linear and **fast_grouped_mm** enabled. On clips of at most 32,768 joint tokens with at least 192 GiB available to both the system and the Metal budget at planning time, the planner reserves an extra 3 GiB and uses up to 8,192 rows in eligible projections. It caps the remaining work, including the routing split and residual stream updates, at 2,048 rows. On smaller memory budgets and larger clips the ordinary planner applies. The log shows the effective cap separately. The FP32 attention gate retains the previous 2,048-row boundaries. Using larger batches in that operation changed the short tail in the 640 × 352 trace. After isolating this gate, first-step layer outputs matched the prior INT8 results at 640 × 352 and 896 × 512. See [full videos](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/integrations/magi2/BENCHMARKS.md) for whole-clip comparisons.

## Residual reuse

This setting changes the amount of work performed per sampler call. It differs from **keep_cache**, which retains packed model weights across jobs. A fresh [reuse state](reuse.py) belongs to one clip. It stores two BF16 snapshots of the streams entering and leaving the middle layers of the last complete pass. During a candidate pass, it measures the relative change in the first two layers' output separately for the video and audio. The text rows are excluded from this decision. Both changes must be finite and within limits.

| Policy | First full steps | Last full steps | Consecutive hits allowed | Video limit | Audio limit |
|---|---:|---:|---:|---:|---:|
| Guarded | 4 | 3 | 1 | 6.5% | 7.5% |
| Fast | 3 | 2 | 2 | 8% | 9.2% |
| Alternate | 2 | 1 | 1 | 20% | 26% |

Alternate is an experimental, more permissive policy for the 16-step preview. It starts with two complete passes, allows at most one hit at a time and always evaluates the final step in full. At 16 steps this caps reuse at seven calls. It can affect motion, facial detail, the spoken words and sound effects. Compare it with the same seed with reuse off.

On a hit the wrapper adds the difference between the two snapshots to the current input in FP32 chunks and runs the final two layers. The scheduler still updates both modalities. The reader can bypass all expert banks because it makes this decision before starting prefetch on that pass. The server log records the changes and each decision. The report lists full evaluations separately. At 896 × 512 the two snapshots occupy about 2.83 GiB. Never include a reuse result among full-depth benchmarks without showing the hit count.

The idea of checking both modalities and the initial Guarded and Fast thresholds come from [Alisson's MAGI-2 W4A8 wrapper](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/c79f6600f6a1346cddce159894cb6273390c35a9/backend/w4a8_ops.py#L1411-L1460). This lab implements the decision locally for Metal with bounded FP32 temporaries, GPU snapshots and prefetch suppression. No files or packages from that project are needed.

## Validation

The original development checks covered tail masking, unequal head counts, memory
layouts, repeated expert routes and sink correction. The lab scripts and model
captures are local. Use the [packaged measurements](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/integrations/magi2/BENCHMARKS.md)
for recorded whole-clip costs and the [installation guide](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/integrations/magi2/README.md)
for the offline verifier and workflow selections.

## Sources

The grouped expert kernel adapts the [local M5 INT8 GEMM schedule](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/_patches/int8_ext/int8_gemm.mm), source SHA-256 `2d6c2cb7fc7d804228389ec288af3e7444dc2b7c10b0978d5dffe2f6dad89778`. It includes work from Cider, Copyright (c) 2026 Mininglamp contributors ([MIT license](licenses/cider-MIT.txt)).

The [shader](magi2_dense.metal) adapts the tiled variant of the [local optimization pack](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/_patches/int8_attention_mps.metal), source SHA-256 `ff31567b6d0076db6eb33f1335fbe94a4e241c27377367e69d9a569b12db2a0b`. Changes include grouped heads, partial tiles and zero-value sink handling. The [pack license](licenses/LICENSE) and [original notices](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/THIRD_PARTY_NOTICES.md) apply to the adapted material.

The matrix fragments and online softmax derive from CCV revision `6a611be1aab6470ae279115ae4eaf7e01bc87135` ([BSD notice](licenses/ccv-BSD-3-Clause.txt)). The quantization policy follows the pack's Comfy Kitchen v0.2.38 implementation ([Apache notice](licenses/Comfy-Kitchen-Apache-2.0.txt)). The model and wrapper have [their own terms](../ComfyUI-MAGI2Wrapper/LICENSE).
