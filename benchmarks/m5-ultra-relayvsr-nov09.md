# RelayVSR video upscaling

November 9, 2026 · M5 Ultra 80 GPU / 256 GiB · macOS 27.0.1 · ComfyUI nightly
`fca60fe7` · PyTorch 2.15.0 · Comfy Kitchen 0.2.41.

**The user's ×2 and ×4 RelayVSR workflows run 1.9× and 2.5× faster than stock
ComfyUI, with the same bytes: 48.3 → 25.4 s and 227.3 → 91.2 s. The keyframe
latent and every decoded frame are byte-identical to stock.**

## Workflow

The core RelayVSR graph is LoadVideo → GetVideoComponents → RelayVSRConditioning
→ KSampler (1 step, CFG 1, euler / simple) → VSR Decode → CreateVideo →
SaveVideo. The input clip is `MiniMax_H3_00085_.mp4`: 864×480, 294 frames,
24 fps, with audio. The models are `relayvsr_x2_lightx2v_int8_convrot` /
`relayvsr_x4_int8_convrot` with their `relayvsr_flash_vae_x2/x4_fp32` decoders.

RelayVSR runs a Wan 2.2 5B DiT for one step on every 15th frame (21
keyframes). Its "Flash" decoder then rebuilds every frame from the keyframe
latents and the low-quality frames: a 10-block transformer per frame with
Kitchen `window_attention`.

## Results

Warm runs. Stock is ComfyUI without the pack, launched with
`--use-pytorch-cross-attention`, the attention backend the pack selects. The
default sub-quadratic stock run takes 48.5 s / 227.0 s and gives different
bytes.

| | Stock | Pack before | Pack now |
|---|---:|---:|---:|
| ×2 total | 48.3 s | 49.9 s | **25.4 s (1.90×)** |
| ×2 keyframe DiT | 5.5 s | 6.7 s | 5.3 s |
| ×2 Flash decode | 36.9 s | 37.4 s | **14.2 s** |
| ×4 total | 227.3 s | 232.1 s | **91.2 s (2.49×)** |
| ×4 keyframe DiT | 29.1 s | 33.5 s | **25.6 s** |
| ×4 Flash decode | 179.3 s | 179.9 s | **46.7 s** |
| Save video (×2 / ×4) | 3.6 / 9.6 s | same | same |

Byte checks, as sha256 of the sampler latent and the decoded frames:

| | Latent | Frames |
|---|---|---|
| ×2 stock | `2481166c5632` | `3965f935f91b` |
| ×2 pack now | `2481166c5632` | `3965f935f91b` |
| ×4 stock | `baccd5fc28b0` | `042aebf915b4` |
| ×4 pack now | `baccd5fc28b0` | `042aebf915b4` |

The totals include about 2 s (×2) / 9 s (×4) between nodes in repeated runs,
when the previous run's cached 23 GB (×4) output is released. The stock runs
pay the same cost.

## What changed

1. **Keyframe DiT: the INT8 route stands down.** On MPS, stock ComfyUI runs INT8
   ConvRot checkpoints as weight-only W8A16. The pack's W8A8 INT8 kernel changed
   RelayVSR's bytes, as a documented quantization change, and was about 20%
   slower here: fp16 activations, one step. While RelayVSR's DiT runs, every
   INT8 entry point now keeps ComfyUI's forward (`ASFP8_RELAYVSR_INT8=1` restores
   W8A8).
2. **Window attention without the Python loop.** Kitchen's eager
   `window_attention`, the only backend on MPS, slices key crops, rebuilds the
   same boolean mask and runs one masked SDPA per query tile. The pack keeps
   Kitchen's tiles and key order. It caches the gather indices and masks per
   geometry and runs every same-shaped tile of a call as one batched kernel.
3. **Bit-packed masked MPP attention.** On M5+, the tiles run PyTorch's own MPP
   prefill kernel, compiled from the installed, hash-checked headers, with two
   changes:
   - The boolean mask is read as one 32-bit word per (row, 32-key block)
     instead of one byte per element. The mask cost native SDPA 2.1× (16.0 vs
     7.5 ms unmasked on the ×4 tiles).
   - Key blocks with no visible key are skipped. Such a block adds exp2(−∞) = 0
     to the softmax sum and 0 @ V to the output, and rescales both by
     exp2(0) = 1, so the online-softmax state is unchanged. The decoder's head
     dim 64 skips per simdgroup. The DiT's head dim 128 has a threadgroup
     barrier in the P@V loop, so it skips only blocks dead for the whole
     threadgroup.

   Per ×4 decoder call: 10.6 ms, against 5.7 ms for the native SDPA part alone
   before the change plus the loop overhead. The ×4 frame time is 593 → 157 ms.

## Verification

- Single-window decoder references (×2, ×4) and a three-window ×2 reference:
  0 differing values against Kitchen's eager path.
- End-to-end hashes above, both scales.
- `tests/test_relayvsr_fast.py` compares against Kitchen's eager
  `window_attention` byte for byte. It covers the decoder geometries (1, 3 and
  4 planes, fp16/bf16) and the DiT geometry (clamped 22×40 windows, temporal
  context 4), with Kitchen's tile budget lowered to force boundary tiles. It
  also checks the INT8 stand-down.
- Suites: 1817 / 2049 (2.15.0), 1809 / 2041 (2.14.1, with the RelayVSR tests
  skipped on its Kitchen 0.2.40).

## Not adopted

- **Window mask computed in the kernel** from the tile geometry with integer
  division: 4× slower than native. Per-tile query/key code tables: 2.5×
  slower.
- **Skipping with the byte mask:** no gain. The mask read, not the matrix work,
  was the cost.
- **Reading K/V straight from the planes** instead of gathering the crops
  (2.6 of 10.6 ms per ×4 decoder call): it needs indexed fragment loads in the
  MPP kernel. Left for later.

Harness: `diagnostics/relayvsr/` (`run.py`, `bench_node/`, `profile_flash.py`,
`bench_*.py`).
