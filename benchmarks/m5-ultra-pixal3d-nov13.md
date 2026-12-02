# Pixal3D and Trellis 2 image-to-3D

November 13, 2026 · M5 Ultra 80 GPU / 256 GiB · ComfyUI nightly `fca60fe7` ·
PyTorch 2.15.0 · Comfy Kitchen 0.2.41.

**Three image-to-3D workflows run 2.3–2.5× faster than stock, and the
multi-view one, which crashed on MPS in stock ComfyUI, now completes. Every
deterministic node gives stock's bytes.**

| Workflow | Stock | Pack |
|---|---:|---:|
| Pixal3D multi-view (4 views) | crash; 267.5 s with only the crash fixed | **118.5 s** |
| Pixal3D single view | 172.7 s | **72.1 s (2.40×)** |
| Trellis 2 single view | 299.3 s | **118.1 s (2.53×)** |

Single runs of the complete workflows as saved by the user
(`3d_pixal3d_multi_views.json`, and `3d_pixal3d_trellis2_image_to_model.json`
with its switch in both positions), in the normal launch mode. Stock ran with
`--use-pytorch-cross-attention`.

## Pipeline

1. Remove the background (BiRefNet); MoGe estimates the field of view for
   single-view Pixal3D.
2. Encode the DINOv3 conditioning.
3. Sample four stages with an INT8 ConvRot Trellis 2 transformer: structure,
   shape, 1536 upsample, texture. The large stages run 12,535–20,082 tokens.
4. Decode with the sparse shape and texture VAEs: 3.8–7.3 M voxels,
   7.6–15 M faces.
5. Post-process: remesh, decimate to 700k faces, unwrap, bake a 4096² texture,
   normals and ambient occlusion, export GLB.

## What was wrong and what changed

1. **Multi-view crash (stock too).** `Trellis2TextureStage` raised `value
   cannot be converted to type int32_t without overflow`. The multi-view code
   selects each view of a `[4, 1024, 1024, 1024]` feature stack with
   `feat[v::views]`. That leaves a size-1 dimension with a stride of 2³²
   elements, which MPS `grid_sample` cannot represent. `trellis2_mps` re-views
   the tensor with an in-range stride: no copy, same bytes.
2. **`torch.bincount` on MPS** costs about 4.4 µs per element: 27 s for 6.3 M
   indices, against 8 ms on the CPU. The sparse tensors call it on every voxel's
   batch index. `bincount_mps` computes unweighted counts on the CPU (exact
   integers). Shape VAE decode: 55–125 s → 4.2–8.0 s. Remesh: about half.
3. **Bake ray casting as Metal kernels** (`mesh_bake_mps`). The AO, normal and
   texture bakes ran wavefront BVH traversals, a UV rasterizer and voxel
   searches as PyTorch loops, with a GPU sync and a dozen indexed ops per
   pass. Six Metal passes replace them: any-hit, closest-hit, closest-point,
   rasterizer, nearest-voxel grid scan and its brute-force fallback. Each
   mirrors stock's visit order, stack clamp, tie rules and float arithmetic. On
   MPS that means no FMA in `cross`, 3-element sums added left to right, first
   occurrence on `min` ties, and round-half-even.

   | Function (4 M queries, 1 M triangles) | Torch loop | Metal | Mismatches |
   |---|---:|---:|---:|
   | `_any_hit_rays_bvh` | 3.5 s | 10–31 ms | 0 |
   | `_closest_hit_rays_bvh` | 7.3–9.0 s | 29–59 ms | 0 |
   | `_closest_points_on_mesh_bvh` | 3.9 s | 46 ms | 0 |
   | `_rasterize_uv_barycentric` (4096², 721k triangles) | 6.9 s | 29 ms | 0 |
   | `_nearest_voxel_sample_gpu` (2 M queries, 3–4 M voxels) | 1.1–2.5 s | 45–169 ms | 0 |

4. **Sampler.** Dense self-attention (12 heads × 128, BF16) takes the pack's
   exact query-cached MPP kernel: 27.6 → 23.2 ms per call at 20,082 tokens,
   byte-identical. The pack's INT8 W8A8 kernel stands down inside
   `Trellis2.forward`: it changed the latents and saved about 3 s.
   `ASFP8_TRELLIS2_INT8=1` restores it.
5. **Conditioning.** The fp32 DINOv3 encode keeps ComfyUI's attention. The
   router's legacy `bmm` route changed its bytes and was not faster.
6. **Device choice.** `te_device_mps` runs BiRefNet and MoGe on the GPU
   (0.2–0.7 s instead of 5.1–5.7 s, and 0.5 s instead of 2.4 s). Their outputs
   differ from the CPU run's.

## Per-stage times (multi-view)

| Stage | Stock path + crash fix | Pack |
|---|---:|---:|
| Background removal, 4 views | 4 × 5.1 s (CPU) | 0.2–0.7 s each |
| Samplers (4 stages) | 73.9 s | 67.9 s |
| Shape VAE decode | 85.5 s | 7.0 s |
| Texture VAE decode | 6.9 s | 6.9 s |
| Remesh | 23.5 s | 13.3 s |
| Texture bake | 19.4 s | 3.6 s |
| AO bake | 18.6 s | 0.3 s |
| Normal bake | 5.3 s | 0.6 s |
| Unwrap / UV atlas | 3.2 / 2.3 s | 3.3 / 2.2 s |

The stock-path column was measured with BiRefNet on the GPU (253.5 s in total);
its background-removal row shows the CPU times a plain stock run pays.

## Exactness

- Stock is deterministic through the texture VAE decode: two runs agree on
  all compared outputs.
- Against the stock code path (with fix 1 and the GPU device choice), the pack
  matches on every node up to there: conditioning, four sampler latents and
  both VAE decodes. That is 39 of 39 outputs for multi-view, 34 of 34 for
  Pixal3D single view and 32 of 32 for Trellis 2 single view.
- `RemeshMesh` is not deterministic in stock: two identical stock runs give
  different meshes. The AO bake draws its rays from an unseeded `torch.rand`.
  Nodes after the remesh therefore cannot be compared by hash. The bake kernels
  are checked against ComfyUI's own functions on identical inputs: 0 mismatches
  in every hit, distance, face, point, barycentric and colour.
- Without `--use-pytorch-cross-attention`, ComfyUI's sub-quadratic attention
  runs the fp32 DINOv3 and MoGe encodes, as it does in stock, so the
  conditioning differs from the flagged reference. The sampler's BF16
  attention is PyTorch SDPA's bytes in both launch modes.

## Launch mode changes the object, not the speed

Trellis 2 single view takes 118.1 s in the normal launch mode and 108.5 s with
`--use-pytorch-cross-attention` (two runs each: 118.1 / 118.2 s and
107.6 / 108.5 s). The two modes build different meshes. The flag changes which
attention runs the fp32 DINOv3 encode, so the conditioning differs, and the
shape stage then produces 18,420 tokens and 15.0 M faces instead of 20,022
tokens and 16.9 M faces. Every later stage scales with that size. Stock's own
run in this table had 19,999 tokens.

## Remaining time (multi-view, 118.5 s)

- **Samplers, 68 s:** compute-bound dense attention and W8A16 GEMMs.
- **Remesh, 13 s:** scipy Delaunay and KD-tree on the CPU, plus torch graph-cut
  loops.
- **VAE decodes, 14 s:** sparse convolution gathers and GEMMs.

## Verification

`tests/test_trellis2_mps.py` (6 tests) and `tests/test_mesh_bake_mps.py`
(9 tests, each kernel against ComfyUI's function, exact). Suites: 1832 / 2064
on PyTorch 2.15.0 and 1824 / 2056 on 2.14.1.

Harness: `diagnostics/pixal3d/`. `run.py` replays a saved API prompt with
per-node timings and output hashes. Also there: `convert.py` (workflow → API
prompt, checked against a real prompt), `cmp.py`, `bisect.py`, a sampling
profiler in `bench_node/`, and `ray_check.py` / `raster_check.py` /
`voxel_check.py`.
