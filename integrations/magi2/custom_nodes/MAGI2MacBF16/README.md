# MAGI-2 BF16 for the M5 Ultra

This experimental ComfyUI node accelerates the Apple Silicon wrapper’s standard dense BF16 computation with the **MAGI-2 INT4 ConvRot** checkpoint. The INT4 model files stay unchanged. All 40 transformer layers run on every denoising step. The node only acts on the workflow connected to it.

## Use

1. Place the `MAGI2MacBF16` directory beside the **patched Apple Silicon** `ComfyUI-MAGI2Wrapper` in `custom_nodes`. If a custom-node allowlist is active, include `MAGI2MacBF16`. Restart ComfyUI.
2. Connect **MAGI-2 Block Swap → MAGI-2 · M5 Ultra BF16 (experimental) → MAGI-2 Model Loader**. Set 64 experts per batch and 2,048 tokens per chunk. Keep prefetch and fast grouped multiplication enabled.
3. For the 256 GiB test Mac, use a 156 GiB Metal cache for the short test or 150 GiB for Breakwater and 0 GiB separate host cache. The existing memory planner can lower that limit. Leave the external drive attached for the entire job.
4. Switch all three options off to pass the original settings through. Removing the node and linking Block Swap directly to the loader also restores the original behavior. Keep the INT8, spatial and reuse selector out of this graph.

The standalone node enables BF16 attention, expert dispatch and direct weight expansion with the existing Apple wrapper. To reproduce the complete acceleration, use the matching `backend/stream.py` from the supplied optional patch. The patch looks for a plan attached to this node’s swap settings. It leaves the original computation in place when no plan is attached. Check the bundle instructions before changing an installation.

## Switches

| Option | Operation |
|---|---|
| BF16 attention | Keeps every key and value in BF16. Places the learned sink in the last tile. Uses the same FP32 accumulation and online softmax reduction order as the tested PyTorch prefill kernel. |
| BF16 experts | Combines gate, up projection and activation with the original BF16 rounding points. Uses a fixed-shape transform for groups of 256 channels. Preserves routing, stable token order, short-tail handling and the final reduction. |
| Direct unpack | Expands one bounded dense weight directly into its BF16 destination. With the matching stream patch, also enables the FP32 router and residual products, merged rotations and 8,192-row batches. For the full tested path leave all three switches on. |

The optional plan needs an identity-ordered, unpadded 8,192–65,536 token sequence, four residual streams and at least 20 GiB of available memory at the start of the layer. The 2,048-token setting controls the original chunk boundaries. Complete groups can run together. Each shorter remainder retains its original matrix size. Weights remain INT4 on disk, activations stay BF16 and the same FP32 products, sums and cast points are used.

## Compatibility and scope

The test machine runs macOS 27.0.1, PyTorch 2.15.0 at `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`, and ComfyUI `cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733`. The optimized wrapper has local changes to `e093f1b49c65b4f7d4815b853353ff83f4f43640`. The experimental selector checks the relevant wrapper hashes in `backend.json` as well as macOS, GPU and PyTorch. Untested combinations leave the input settings in place and log a warning. A missing or altered PyTorch kernel header stops compilation. After an update, repeat the paired numerical comparisons before changing the version checks.

Use the MAGI-2 sampler with the tested inference settings. Unexpected attention layouts use the wrapper’s reference implementation. The node rejects a conflicting selector or a different expert schedule. It contains no monkey patches, model weights, trace recorder or external download. Exactness has been tested on the cases in the accompanying report. Different prompts and shapes can change routing and boundary conditions.

The implementation reuses prefill fragments from the installed PyTorch headers. See [PyTorch’s license](PyTorch-LICENSE.txt).

