# Local models on ComfyUI 0.50 · M5 Ultra

29 December 2026 · [Numbered workflows and controls](../integrations/m5_comfy050/README.md) · [Weights and sources](../integrations/m5_comfy050/models.md) · [Run data](data/comfy050-models-dec29.json)

**Wan 2.1 ID-V2V is worth keeping for video restyling.** Its four-step example took 385.75 seconds in vanilla ComfyUI, 372.01 seconds with only the Metal attention correction, 115.29 seconds with the Apple pack and 74.42 seconds with optional dense INT8 attention. That is **5.00×** against the corrected reference. Use **14** for the standard Apple path or **15** for the faster approximation. For a quick installation check, **01** runs on the included ceramic owl and can reproduce the stock pixels.

## What the times cover

Apple M5 Ultra, 80 GPU cores, 256 GiB unified memory, macOS 27, PyTorch 2.15.0, Comfy Kitchen 0.2.45 and [ComfyUI cf82f2ac](https://github.com/Comfy-Org/ComfyUI/commit/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733), 18 commits past v0.50.0. All runs used local models. The [earlier upgrade regression](m5-ultra-comfy0500-dec29.md) covers the established workflows.

- **Vanilla** means this core without the Apple pack. **Apple** means the same core with the pack loaded. Both use a diagnostic observer. A changed workflow or precision is identified separately. Model weights stay the same within each pair.
- Whole-job times run from ComfyUI execution start through success, including file output and diagnostic work, excluding application startup and queue wait. Node times synchronize Metal and exclude the observer’s output hashing. A sampler can include loading, compilation and adapter setup. Warm ImageSR runs forced fresh computation with weights already loaded.
- These are individual runs, with different cache states. Some of the initial runs overlapped checkpoint downloads or a CPU baseline. The process peak is the macOS lifetime physical footprint of each worker. Later jobs in one worker can inherit its high-water mark. It excludes other processes and the system file cache.
- **INT8 ConvRot** describes the checkpoint. Depending on the layer, the Mac can multiply INT8 inputs and weights, use higher precision activations or expand weights. Quantized attention is a separate choice. Only explicit reference checks establish equality for the inputs measured here.
- The [JSON data](data/comfy050-models-dec29.json) give the worker mode, graph fingerprint, timings, selected tensor hashes, token counts, kernel counters and decoded-output checks. Diagnostic controls and production examples have distinct names. Per-frame comparisons decode the saved H.264 streams to RGB. PSNR and absolute errors measure changes, which can include encoding differences. They do not rank visual quality.

## Video

### Wan 2.1 ID-V2V · 14 and 15

A fictional mechanic turns toward the camera in a daylight hangar. The edited first frame changes the lighting to night. All four use the same video, guide, seed 3, 832 × 480, 81 frames at 24 fps and four sampling steps. The saved output is silent and lasts 3.375 seconds. This is the ComfyUI keyframe workflow. It does not evaluate the separate foreground preprocessing in the [authors' pipeline](https://github.com/Eyeline-Labs/ID-V2V).

| Path | Whole job | Sampling | Lifetime peak | Against vanilla time |
|---|---:|---:|---:|---:|
| Vanilla | 385.753 s | 363.108 s | 88.75 GiB | 1.00× |
| Core + MPS tile limit only | 372.006 s | 347.149 s | 64.13 GiB | 1.04× |
| Apple, default attention | 115.293 s | 91.170 s | 71.66 GiB | 3.35× |
| Apple, Dense Metal | **74.422 s** | **59.106 s** | 70.57 GiB | **5.18×** |

**Use the guard-only output as the quality reference.** Vanilla generated a recognizable scene, but the stock Metal path silently changed the attention calculation at this size. The same vanilla graph with only a query tile bound kept every key and reduced peak memory by 24.62 GiB. It changed 192 long self-attention calls at 40 heads and 32,760 tokens. All 352 cross-attention calls kept their settings. The corrected and vanilla videos differ at 25.80 dB PSNR. The stock timing is included for comparison with a clean install.

Against this corrected reference, standard Apple was **3.23× faster** and its decoded result measured **42.88 dB** with a mean absolute difference of 1.23 levels out of 255. Dense Metal took **one fifth of the time** and measured **37.93 dB** with a mean absolute difference of 1.30. The numerical test below reproduced a large error in the stock attention operation on 7 of 40 heads with matching synthetic FP16 tensors.

Dense Metal kept all keys on the eligible attention calls. Its router counted 192 INT8 calls and 352 fallbacks. The separate W8A8 linear count was 2,276. Quantization changed pixels. The encoded default Apple clip measured 25.80 dB against vanilla. Dense Metal measured 37.83 dB against Apple default and 25.69 dB against vanilla. Inspect the face, aircraft reflections and hangar edges in motion when deciding between them.

A CPU-only Vision check found one face in every frame of this synthetic example. For a rough timing marker, take the first of three consecutive frames with an estimated absolute yaw of 45° or less. That was frame 17 in the source, the corrected control and both Apple clips, and frame 16 in vanilla. Median absolute yaw differences from the source were 2.33°, 3.41°, 3.51° and 3.58° respectively for vanilla, corrected control, Apple and Dense Metal. This marker depends on lighting and threshold. Near 30°, small estimates fluctuated around the cutoff and the detected crossing ranged from frame 22 to 40. The check cannot establish identical expressions or lip sync.

The model and UMT5 encoder both use INT8 ConvRot. The pre-existing UMT5 is a 6,743,849,737-byte variant with FP16 token embeddings. The [model list](../integrations/m5_comfy050/models.md) identifies the smaller, differently hashed public file of the same name. The local file matched the [Winnougan UMT5 build](https://huggingface.co/Winnougan/Wan2.2-INT8-Convrot/blob/eb9b397a8df4462bea32903f84264ef26696a454/umt5_xxl_int8_convrot.safetensors) by SHA-256. The benchmark retained that encoder.

### MiniMax H3 Character Swap 1.5 · 11 and 12

The source is one continuous 124-frame shot lasting 5.17 seconds at 24 fps. The portrait and performance are synthetic. Workflow 11 uses H3 reference-to-video, the INT8 Qwen3-VL 32B encoder, the INT8 video VAE, character adapter v1.5 and the four-step Turbo adapter. Both adapters run at inference time across 208 targets, with no merged updates. The output grid is 864 × 480 after model rounding.

| Path | Initial four steps | Extra sampler | Whole job | Lifetime peak |
|---|---:|---:|---:|---:|
| Vanilla, merged adapters · visually failed | 248.315 s | — | 350.235 s | 76.32 GiB |
| Core + MPS tile limit only, merged adapters | 243.330 s | — | 343.670 s | 60.43 GiB |
| Apple, runtime adapters | 126.521 s | — | **167.700 s** | 65.87 GiB |
| Apple, Dense Metal and 1280 × 704 upscale | **103.726 s** | 90.061 s | 260.059 s | 75.40 GiB |

**Vanilla produced a decodable MP4 with blurred streaks instead of a character.** The app reported success. Visual inspection and a local detector both flagged the failure. No face was detected across 124 vanilla frames. There was one per frame in all three working examples. The failed control appears in the viewer for diagnosis and is excluded from speedup ratios. The four-step vanilla and Apple graphs differ at the two adapter nodes. They use the same seed, input files, model and sampler. A CPU check of other clips overlapped part of the vanilla run.

**The size guard alone restored a clear swap.** In a separate worker the graph, inputs, seed, original adapter merge, MPS precision and ComfyUI dispatcher were identical to the failed control. Only the query tile limit changed. It applied on 200 calls, each with 56 heads and 33,085 tokens. All 1,514 smaller calls kept their original tile sizes. Peak memory fell by 15.90 GiB. Against this working control, the full pack with runtime adapters finished **2.05× faster**. Both working 864 × 480 outputs reached the head-turn marker on frame 16. The character framing and appearance differ, with a decoded comparison of 18.15 dB. The timing ratio describes two usable results with different processing choices.

A separate 22-frame round trip through the INT8 video VAE on the source measured 39.00 dB against the source in both vanilla and Apple. The two reconstructed clips compared at 66.04 dB before MP4 compression. All three short 448 × 256 tests produced recognizable characters with four sampling steps. The vanilla and Apple merged-adapter outputs compared at 30.62 dB. The runtime-adapter result measured 29.04 dB against the same vanilla clip. These controls narrow the fault to the longer workload.

**MPS attention diagnosis.** A random BF16 test at 56 heads, 4,096 query rows and 30,720 keys produced 10,995,479 changed values out of 29,360,128 versus a 512-row reference. The sampled relative error against CPU FP32 was 69.77%. The error exceeded 10% on 21 heads. Probe rows first showed a large discrepancy in the final matrix multiplication of probabilities and values. The pattern is consistent with wrapping a 32-bit batch offset. At 18,944 keys none of the probed heads showed a large error. At 19,200 keys the last head did.

The [router guard](../_patches/attn_router_mps.py) limits the batched score tile to fewer than 2³² elements and preserves the keys, mask and precision. On the 30,720-key case, 2,048 rows reproduced the 512-row result exactly and the sampled error dropped to 0.44%. Five tests through ComfyUI's fallback matched an explicit calculation at the selected safe tile size. Across other tile sizes, small rounding differences can remain. The guard is enabled with the native router and can be disabled separately for diagnosis. The [standalone check](../dev/check_mps_subquad.py) reproduces the observed sizes with synthetic inputs on a large-memory Mac. Across the actual H3 and Wan tile widths it found 24 of 56 and 7 of 40 affected heads, respectively. With the guard, every one of the 50,331,648 tested values matched the 512-row reference across the two shapes. The input clips are separate end-to-end checks.

The initial sampler was 18.0% shorter with Dense Metal. The complete second job added a BF16 learned latent resize (7.968 s), two more steps and a larger decode. H3 routed 200 of 200 calls in the initial pass and 100 of 100 in refinement through its dense INT8 backend. Reference and guide approximation was on. Text and audio query rows remained protected. Both files include an audio stream.

### H3 Forecast Cache · 13

Keep SOL attention fixed and compare the sampler. At 832 × 480 and 124 frames, threshold zero took **112.450 s**. Threshold 0.20 with up to two consecutive skips forecast 6 of 20 evaluations and took **91.271 s**, an 18.8% reduction. Whole jobs were 141.492 and 102.051 s. The second job reused loaded components. Both control clips used the FP16 video VAE. Their encoded frames differ at 28.84 dB PSNR. Inspect the eyes and head turn before increasing the reuse threshold.

The **installed INT8 ConvRot video VAE** run reproduced the same Forecast sampler tensor hash from the same seed. Video decode took **6.823 s**, down from 9.870 s with FP16. The job finished in 96.630 s and peaked at 53.28 GiB. Sampling also varied between runs, so the decode node is the fairer scope here. Decoded audio matched exactly. Mean absolute frame difference was 1.438 RGB levels out of 255 at 42.05 dB PSNR. The workflow ships with the INT8 VAE.

## Images and materials

### Kandinsky ImageSR 2.0 and RAVU · 01 and 02

The same 384 × 384 owl and INT8 ConvRot weights were used throughout. The 4× result used 1024 px tiles. The selector acts only on this model's diffusion evaluation. Stock math keeps weight-only W8A16 and the original attention choice. Fast permits W8A8 and the Apple router.

| Warm path | VAE encode | One-step sampler | VAE decode | Whole job | Against vanilla |
|---|---:|---:|---:|---:|---|
| 2× vanilla | 0.082 s | 0.582 s | 0.114 s | 0.850 s | Reference |
| 2× installed stock math | 0.091 s | 0.514 s | 0.074 s | 0.747 s | All stages matched |
| 2× fast | 0.065 s | 0.261 s | 0.079 s | **0.481 s** | 54.02 dB |
| 4× tiled vanilla | 0.625 s | 3.547 s | 0.827 s | 5.187 s | Reference |
| 4× tiled installed stock math | 0.300 s | 3.158 s | 0.515 s | 4.143 s | All stages matched |
| 4× tiled fast | 0.303 s | 1.719 s | 0.515 s | **2.712 s** | 51.40 dB |

All 16 tensor hashes matched between vanilla and the deployed stock-math setting. The four stages were VAE encode, sampling, VAE decode and color transfer on each size, both first and warm. Disabling only W8A8 left a rounding difference on the longer tiles. That is why the selector also restores the original attention route. Stock math took 3.794 s on the first small run versus vanilla's 1.878 s. The fast comparison uses final 8-bit RGB values, with mean absolute differences of 0.221 and 0.311 out of 255.

RAVU completed a 2× resample in 0.070 s. It uses no learned checkpoint and solves a simpler task.

### Comfy Tatami · 05, 06, 18 and 19

The brick test produces 1024 × 1024 base color, ambient occlusion, 16-bit height, normal and roughness maps. The five material LoRAs use the same Qwen Image Edit 2509 INT8 ConvRot base. The tested acceleration avoids merging a large adapter into the checkpoint for each map.

| Image to five maps | Whole job | Lifetime peak | Relative to vanilla |
|---|---:|---:|---:|
| Vanilla, merged | 52.581 s | 29.08 GiB | 1.00× |
| Apple, merged · 18 | 45.660 s | 30.21 GiB | 1.15× |
| Apple, runtime adapters · 05 | **15.358 s** | 37.75 GiB | **3.42×** |

The runtime maps stayed aligned. Pixel correlations against vanilla were 0.99972 for base color, 0.99767 for occlusion, 0.98822 for height, 0.99988 for normals and 0.99976 for roughness. Height changed the most. Keep **18** or **19** as merged controls if fine relief matters. The input brick close-up has a visible seam when repeated. Tileable convolutions cannot fix every edge mismatch.

Workflow **19** generated a tile with H3 Image at six steps and then merged adapters for the five maps in **103.105 s**. Its cold CLIP load took 27.45 s. Running only the mapping stage on the saved H3 PNG with runtime adapters took 30.205 s, with 4,200 native W8A8 linear calls. That test includes input quantization to PNG and omits H3 generation. Map correlations with the merged branch ranged from 0.99039 to 0.99991. The JSON reports edge-to-edge error and ordinary adjacent-pixel error separately on both axes.

The installed end-to-end **06** took **42.828 s** and peaked at 84.69 GiB. H3 reproduced the merged control's source texture pixel for pixel. The corresponding CLIP load dropped to 3.44 s and H3 sampling to 12.84 s, so the full gain includes cache effects. The five material samplers alone totaled 19.62 s with runtime adapters versus 43.72 s merged. The map correlations ranged from 0.98857 for occlusion to 0.99992 for normals. Every wrap seam measured below the corresponding mean interior difference in both axes for this texture.

### SenseNova U1.6 · 16

The 8B MoT checkpoint, eight-step adapter and 9B prompt enhancer used the same 1024 × 1024 miniature observatory prompt. Direct sampling went from 7.832 to **5.008 s**, with 2,352 W8A8 linear calls. The complete direct job was slower, **14.728 s vanilla versus 16.517 s Apple**. The first checkpoint load alone took 1.262 and 9.979 s respectively. The two outputs measured 23.49 dB PSNR.

With thinking enabled, the template spent 665 generated tokens and passed the original 374 characters through unchanged on this test. Disabling thinking in the supplied workflow produced a clean 1,452-character expansion in 279 generated tokens. The full enhanced job took 20.706 s. Switch enhancement off for the direct prompt.


## 3D

### SDForcer and SUPRA-Tex · 03 and 04

**SDForcer produced a textured GLB in 123.972 s**, with a 47.80 GiB lifetime process peak. Unpatched MPS failed at double-precision geometry operations, so there is no vanilla whole-mesh time. The 1024 structure and shape pass used 12 and 20 steps. Surface and texture used 20 each. The example uses a 2048 px atlas, texture guidance and three guide re-encodes.

The [MPS patch](../_patches/sdforcer_mps.py) transfers only the geometry needed for projection ranking, surface voxelization and visibility to CPU. The large feature tensors and model inference stay on the GPU. The [native ray walker](../_patches/sdforcer_dda.cpp) uses double precision, advances tied axes together and compiles without floating-point contraction or fast math. It runs only for a recognized reference implementation. The original CPU routine handles other implementations and missing compiler tools.

- **33,233 first-hit rays** matched the CPU implementation, including empty cells, ties and boundary cases. The surface list of 1,512 voxel coordinates, corresponding visibility mask and 197 × 2 projection ranks also matched. These checks cover geometry decisions. They do not establish end-to-end equivalence of the entire network.
- The mesh opened in Blender with 69,642 vertices, 119,996 triangles, no zero-area faces, UVs in [0, 1] and both 2048 × 2048 base-color and metallic/roughness textures. The timed graph ended at GLB save. The installed preview branch separately loaded the saved mesh and emitted the preview in 0.251 s.
- Standalone **SUPRA-Tex** took **37.481 s vanilla and 17.434 s Apple** (2.15×), with lifetime peaks of 26.20 and 23.47 GiB. Most of the gain was in Qwen Image 2.1 text encoding, 24.537 to 3.968 s. Sampling changed little, from 6.139 to 6.001 s. The three front-view maps are distinct from a UV atlas.

### Direct3D-V3 refine · 17 and 20

**Start with 20 for this owl.** The 512-grid, front-only pass avoided the large ridges around the eyes, wings and back seen in the longer two-view result. Some fine edges are softer than in the source GLB. Keep the SDForcer original for its material. The offline viewer lets you rotate each pair with linked camera controls, identical lighting and no texture. It uses the original vertex positions and triangle indices, with display normals computed consistently across UV seams.

| Single-view refinement · 15 steps | Vanilla | Apple |
|---|---:|---:|
| Conditioning | 32.659 s | 2.329 s |
| Sampler | 23.613 s | 14.021 s |
| Remeshing | 6.349 s | 2.933 s |
| Whole job | 63.269 s | **20.368 s** |
| Process peak | 20.51 GiB | 9.54 GiB |
| Output triangles | 359,942 | 359,952 |

The identical submitted control graphs used 15,444 surface tokens, a whole-frame guide and the 512 INT8 ConvRot checkpoint. The Apple run was **3.11× faster**. Conditioning includes the image encoder. The sampler hashes differ. In Blender, 32,768 samples in each direction gave a median surface distance of 0.00058% of the original bounding box’s longest side, and 0.00553% at the 95th percentile. We sampled points uniformly by surface area and measured against the nearest triangle on the other mesh without realignment.

During preparation, ComfyUI read the saved named 512 settings over a draft's positional 1024 values. The recorded graph and token count confirmed the 512 run. The distributed workflow sets both to 512, removes an unused background model loader and uses a unique output prefix. All remaining inputs and active nodes match the measured graph.

**Three-stage comparison · 17**

The included textured mesh and matching front and top renders produced a refined GLB in **599.626 s**. The worker peaked at 31.04 GiB. The result has 179,967 vertices and 359,930 nondegenerate triangles. The GLB contains positions only. Keep the SDForcer original for its textures.

| Resolution | Surface tokens | Steps | Sampling |
|---|---:|---:|---:|
| 512 | 15,444 | 15 | 28.007 s |
| 1024 | 62,020 | 15 | 117.925 s |
| 1536 | 140,871 | 15 | 437.084 s |

The earlier [vanilla 396–405 s and Apple 105–106 s](m5-ultra-new-models-dec14.md#direct3d-v3) are a separate matched pair with 6,221 / 25,398 / 57,809 tokens on a smaller mesh. The 1536 pass alone on this owl has 2.44× as many tokens. There is no matched vanilla measurement for the full three-stage owl. The 95th-percentile deviation from the original mesh was 0.56% of the bounding box length in this pass and 0.35% with the shorter front-only workflow. The view count, masking and number of stages all changed, so the two times are separate workloads.

## Text generation · 07 and 08

Both selected preview checkpoints bundle real draft weights. Muse-Glimmer 1.5 30B uses W4A8 with 224 DFlash tensor entries. The English-oriented Qwen 3.8 27B uses W4 plus W3 MLP weights, with 226 DFlash entries and an MTP head. The existing ordinary 27B checkpoint lacked the DFlash head. A checkpoint with MTP alone cannot serve as a DFlash benchmark.

### Vanilla versus Apple

A fixed greedy prompt describes a ceramic teapot in a rainy window. The short control disables speculation. It limits output to 16 tokens because vanilla places the encoder on CPU and spends over 11 seconds per decoded token. **Both models matched 16 of 16 token IDs** between vanilla and Apple. Times include prompt processing. The last column also includes the loader and graph overhead.

| Model and path | First token | 16-token generation | Tokens/s after first | Whole graph |
|---|---:|---:|---:|---:|
| Muse vanilla | 15.495 s | 196.031 s | 0.083 | 196.970 s |
| Muse Apple | 5.774 s | **7.344 s** | 9.56 | **10.370 s** |
| Qwen vanilla | 55.792 s | 229.211 s | 0.086 | 229.932 s |
| Qwen Apple | 5.950 s | **7.529 s** | 9.50 | **10.403 s** |

Those gains include moving the work from CPU to Metal. The Apple worker used more unified memory. Short-run peaks were 33.09 → 57.63 GiB for Muse and 11.18 → 28.32 GiB for Qwen. Compare the next table to isolate the choice of decoding strategy within the pack.

### Ordinary generation, DFlash and MTP

Same prompt, capped at 96 greedy tokens, loader excluded. Ordinary ran first in each worker. Later jobs could reuse loaded weights, allocation and compilation. Tokens/s starts after the first token. The verifier counts accepted draft tokens over proposals across all blocks, including the final truncated block. A width of eight includes the current token and up to seven proposals.

| Model | Strategy | Generation | Tokens/s after first | Accepted / proposed | Blocks |
|---|---|---:|---:|---:|---:|
| Muse | Ordinary | 15.023 s | 10.95 | — | — |
| Muse | DFlash-8 | **11.271 s** | **13.11** | 45 / 357 | 51 |
| Muse | DFlash-16 | 15.507 s | 11.69 | 43 / 795 | 53 |
| Qwen | Ordinary | 13.882 s | 11.51 | — | — |
| Qwen | DFlash-8 | 9.984 s | 17.31 | 55 / 294 | 42 |
| Qwen | DFlash-16 | 11.216 s | 14.44 | 56 / 615 | 41 |
| Qwen | Native MTP via auto | **9.832 s** | **17.86** | — | — |

The two example graphs expose DFlash-8 by default and permit a longer 240-token answer. Width 16 paid to verify extra proposals for almost no increase in accepted tokens. Native MTP was close to DFlash-8 on Qwen. A single 0.15-second difference does not establish a general winner.

Both Qwen widths and native MTP matched all 96 ordinary tokens. The Muse DFlash widths matched each other. They shared the first 53 tokens with ordinary Muse and then diverged. A separate long-prompt retrieval check with Muse crossed the 2,048-token window and returned the requested word using adaptive DFlash. These are individual checks of the code paths and outputs.

### Packed text kernels and memory

The updated [Metal kernels](../_patches/textgen_direct.metal) and [dispatcher](../_patches/textgen_direct.py) read the Qwen three-bit groups directly and handle 9–16-row verification with two banks. Dispatch checks the layout, dimensions, dtype and arithmetic against reference operations. With enough memory, multirow verification still favors cached matrices. Direct reads save memory when those matrices would be costly.

- Three real Qwen layers, each with gate, up and down projections, yielded **802,160,640** matching BF16 weight values and **16,293,888** matching output values for 1–16 rows. The comparison used Comfy Kitchen dequantization and PyTorch linear operations. A separate 40-case synthetic stress test covered 9–16 rows across five formats.
- After a four-token warm-up, Qwen generated the same 128 ordinary tokens in 14.065 s with the direct W3 path disabled and 13.927 s with it enabled. The lifetime peak fell from **69.41 to 31.36 GiB**. The practical gain is memory headroom.
- Forcing packed multirow verification with DFlash-16 preserved the 96 Qwen token IDs, reduced peak footprint from 79.79 to 31.43 GiB and increased generation from 11.216 to 18.34 s. The direct path recorded 7,872 W3 and 10,368 W4 products at 16 rows. The cached run's peak includes earlier jobs in that process.
- Muse ordinary direct generation used 57.63 GiB compared with 106.61 GiB for its cached control. The token sequence matched, and the cached run finished sooner. See the [precision controls](../integrations/m5_comfy050/README.md#precision-and-compatibility) before forcing lower-memory behavior.


## Audio · 09 and 10

The paired text-to-audio test used a new instrumental request for plucked viola and marimba, 91 bpm in 7/8, with no reference recording. Each saved file contains 12 seconds of 48 kHz stereo audio. The accelerated output then served as the only source for the cover. The cover pipeline uses SheetSage2. Both the ACE Music Flash and YuE2 checkpoints use INT8 ConvRot.

| Text to instrumental | Vanilla | Apple |
|---|---:|---:|
| Plan and score node | 1,244.837 s | 17.648 s |
| ACE encoding | 224.442 s | 3.471 s |
| YuE2 sampling | 46.778 s | 1.812 s |
| Whole job | 1,518.790 s | **29.804 s** |
| Process peak | 11.43 GiB | 26.82 GiB |

The large change includes moving text generation off the CPU. Identical seeds did not produce identical scores. Vanilla emitted 1,849 tokens including 1,668 score tokens. Apple emitted 2,382 including 2,204 score tokens. Use the whole times as observations for this request. The stock run also overlapped other tests. The installed template **09** uses the same generation values and an advanced FLAC save node instead of the earlier basic saver.

The **cover** used the same saved source on both paths. The vanilla CPU stage overlapped short component checks. Two valid stereo files do not establish that the generated arrangements or meter match.

| Cover of the 12-second example | Vanilla | Apple |
|---|---:|---:|
| SheetSage2 transcription | 12.628 s | 2.189 s |
| ACE encoding | 352.576 s | 6.073 s |
| YuE2 sampling | 6.908 s | 1.794 s |
| Whole job | 378.202 s | **13.974 s** |
| Process peak | 16.68 GiB | 19.32 GiB |

## Installation and verification

The measurements below describe the original test set. The [release library](../integrations/m5_comfy050/README.md) keeps the seven examples that exercise Apple Silicon nodes. The remaining tests used stock graphs.

- The [coverage table](data/comfy050-template-coverage-dec29.csv) maps 55 model references in eight new local templates and four updated templates. 18 filenames were present at the original audit. 53 now resolve by filename. The other two references use the INT8 alternatives described above. The updated H3 text, image and reference templates share the tested BF16 upscaler.
- The [manifest](data/comfy050-inventory-dec29.json) covers all 20 examples, including models introduced separately in core. It lists 51 distinct model files totaling 251.61 GiB. Of these, 29 files totaling 121.70 GiB were downloaded and 22 reused. Nineteen are INT8 ConvRot. All 29 new and 22 existing SHA-256 digests matched publisher metadata. All SafeTensors sizes, offsets and tensor counts were checked.
- The installed frontend imported all **20/20** GUI workflows with no missing node classes. All API exports matched the benchmark JSON. They passed backend validation in isolation and again with 1,114 nodes registered in the production custom-node set. Execution checks used private workers, including the deployed precision selector, the full runtime text-to-material graph and Forecast Cache with INT8 decoding. The tests used saved outputs for some downstream checks and shorter output caps for the text generators.
- A separate check of 20 earlier pack API examples validated 15 as supplied and three more with local photo, video and audio inputs. Two earlier H3 SPEED examples require a [separate plugin](../docs/credits.md). The new examples do not use it.
- Eight runtime files were installed after backing up five replaced files. All 325 runtime and web files compared equal between the installed node and the source. Verification included 2,769 passing Python tests with the opt-in M5 kernels, plus 26 passing web tests. Two tests had no runtime bfloat shader to check. A separate optional MLX test requiring an unrelated model download was left off.

See [the workflow guide](../integrations/m5_comfy050/README.md) for individual controls, example installation and file locations.
