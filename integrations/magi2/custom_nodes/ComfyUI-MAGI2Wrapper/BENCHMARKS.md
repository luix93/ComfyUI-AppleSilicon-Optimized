# MAGI-2 on desktop GPUs

These are ComfyUI text-to-video executions on rented single-GPU machines. Both use a **five-second request at 848 × 480**, 12.5 fps, 16 steps and stereo audio. The video decoder produces 65 frames, so the MP4 runs for 5.2 seconds. Every MP4 contains the graph that made it. The workflow and API downloads use the exact same settings.

| GPU | Transformer | ComfyUI total | Denoising | First step | Median of steps 2–16 | Sampled peak VRAM | Files |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4090 | NVFP4 | **21m 13s** | 20m 48s | 85.7 s | 77.5 s | 12.41 GiB | [Avalanche MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx4090/avalanche.mp4) · [workflow](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx4090/avalanche-workflow.json) · [API](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx4090/avalanche-api.json) · [data](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx4090/avalanche-results.json) |
| RTX 5090 | NVFP4 | **29m 44s** | 29m 17s | 118.6 s | 110.0 s | 13.08 GiB | [Rooftop pursuit MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/pursuit.mp4) · [workflow](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx5090/pursuit-workflow.json) · [API](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx5090/pursuit-api.json) · [data](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx5090/pursuit-results.json) |
| RTX 4090 | W4A8 ConvRot | **25m 32s** | 25m 14s | 88.8 s | 92.7 s | 12.50 GiB | [Forest rally MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx4090/rally.mp4) · [workflow](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx4090/rally-workflow.json) · [API](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx4090/rally-api.json) · [data](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx4090/rally-results.json) |
| RTX 5090 | W4A8 ConvRot | **31m 02s** | 30m 38s | 143.1 s | 111.7 s | 13.19 GiB | [Forest rally MP4](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/benchmarks/rtx5090/rally.mp4) · [workflow](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx5090/rally-workflow.json) · [API](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx5090/rally-api.json) · [data](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/benchmarks/rtx5090/rally-results.json) |

Total time covers prompt encoding, loading, denoising, both decoders and MP4 export. It excludes environment setup, weights download time before submission and queueing. Denoising sums the 16 logged step durations. The VRAM column uses the highest sampled driver reading and can miss brief peaks.

The rally benchmark overlaps part of a background NVFP4 download. The NVFP4 benchmarks start with both checkpoints on disk and use different scenes. This measures each machine as configured. It cannot isolate GPU or quantization speed.

## Reproduce the workload

- Use [ComfyUI](https://github.com/Comfy-Org/ComfyUI/commit/f0c5e28f8d8e083bff003c144175964b94e40eaf) and [the tested wrapper revision](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/7fc1c9d) with CUDA PyTorch. The runs used PyTorch 2.8.0.dev20250319+cu128.
- The W4A8 ConvRot rally clips use seed 42. The NVFP4 clips use different prompts and seeds for each machine. The exact text and settings are embedded in the workflows. For other scenes and memory settings, see the [server examples](README.md#sample-renders).
- Both desktops used [Unsloth Qwen3.5-27B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) for prompt encoding. Add `--text-encoder q4_k_m` to the [installer command](README.md#get-started).
- In **Block Swap** the runs used 16 experts, 512 tokens, prefetch and grouped multiplication enabled, a 24 GiB RAM cache and an 8 GiB VRAM cache. The decoder tile size was 512 px. On smaller systems reduce the caches before running these graphs.

## Storage and memory

| GPU | Host CPU | RAM limit | Single-stream disk read test |
| --- | --- | ---: | ---: |
| RTX 4090, 24 GB | Ryzen 9 7900 | 61 GB | 6.2–6.4 GB/s |
| RTX 5090, 32 GB | EPYC 9554 | 62 GB | 6.48 GB/s |

On the 4090, sampling the rally clip read **3.87 TB** over 16 steps. Steps 2–9 averaged 99.0 seconds and 2.43 GB/s while NVFP4 downloaded. Steps 11–16 averaged **87.8 seconds at 2.74 GB/s** after the download finished. Step 10 overlapped the end of the download.

On the 5090, the rally run read **3.89 TB** in total. The 12 steps after the download finished averaged **111.35 seconds at 2.17 GB/s**, with a mean GPU utilization of 27.5%. The lower utilization and process read rate point to a data supply bottleneck on this host.

The tests above read local storage directly. They give a reference for each drive. The sampler also spends time moving weights to the GPU, unpacking them and doing the matrix multiplications. Its effective read rate is the ComfyUI process's storage reads divided by the entire step duration.

With these caches a warm W4A8 step still read about **240 GB** on each host. At 2.5 GB/s that alone takes 96 seconds per step. If you have more system RAM, increasing the RAM cache can reduce repeated disk reads. The [memory guide](README.md#working-with-limited-vram) explains how to adjust it.

## How much still comes from disk?

On a **96 GB RTX PRO 6000 Blackwell** most of the 4-bit transformer can stay in a combination of system RAM and VRAM. During each step the sampler still transfers host-resident weights over PCIe. The 8-bit model puts much more pressure on storage.

The following logs show the actual packed cache sizes after the first step, in **GiB**. The first step also fills both caches. Each clip uses an 848 × 480 five-second request at 12.5 fps and 16 steps. Follow the links for the settings used in each run.

| Transformer | Workflow or data | Shards | RAM cache | VRAM cache | Outside both | First step | Median of steps 2–16 | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 ConvRot | [Leviathan](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/media/leviathan-workflow.json) | 228.04 | 151.97 | 75.00 | 1.07 | 267.6 s | 22.8 s | 11m 57s |
| NVFP4 | [Canyon jump](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/media/downhill-workflow.json) | 253.55 | 178.47 | 74.00 | 1.08 | 156.6 s | 22.2 s | 8m 39s |
| W4A8 ConvRot | [Rain courtyard duel](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/media/duel-workflow.json) | 256.09 | 176.00 | 79.00 | 1.09 | 144.4 s | 23.8 s | 8m 53s |
| INT8 ConvRot | [480p timing log](tests/results/int8-480p-streaming.json) | 452.48 | 180.00 | 76.00 | 196.48 | 421.1 s | 134.7 s | 42m 12s |

“Outside both” subtracts the two measured caches from the total shard size. It includes adapters, small tensors and file headers. The OS may keep some of these pages in memory, so the difference is an estimate of potential traffic. The process read counters above show actual storage activity. Different prompts, host storage and cache budgets affect the timings. Leave room for activations, the OS, ComfyUI and transfer buffers when sizing a cache.

The INT8 run spent **41m 30s denoising**. The first step took just over seven minutes. The final four averaged **116.6 seconds** as storage throughput improved. This run used an external file reader to prefetch upcoming shards, so the ComfyUI process alone accounts for only part of its storage traffic. These numbers describe the tested host and wrapper revision, including its initial cache fill.

## INT8 kernel and memory checks

[Raw measurements](tests/results/int8-rtx-pro-6000.json) · [Tested code](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/175c5fb)

These tests use real INT8 ConvRot weights from transformer layer 2, synthetic inputs and one RTX PRO 6000 Blackwell 96 GB. The GPU held 12.41 GiB of packed weights for that layer. Each number is the median of three runs after warmup. The control disables the grouped INT8 kernel, fused activation and rotation, and multi-head scheduling. Both paths use the same inputs and caching code.

| Input shape | Tokens | Experts / chunk | Control | Optimized | Time saved | Output cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 848 × 480, 65 frames | 27,391 | 128 / 4096 | 435.5 ms | 381.0 ms | 12.5% | 0.9999891 |
| 1280 × 720, 125 frames | 115,768 | 64 / 2048 | 2696.8 ms | 2564.1 ms | 4.9% | 0.9999884 |

The optimized kernel applies each INT8 row scale after the dot product, which changes BF16 rounding. The cosine measures agreement with the control for this layer. Longer runs also depend on storage, routing, prompt length and codec costs.

A separate check asked for a large server configuration with 128 experts per batch, 4,096 tokens per chunk and 76 GiB of VRAM cache. The planner used the effective PyTorch allocator limit on the same GPU. To isolate temporary allocations the test ran the layer **without allocating the planned caches**.

| Allocator limit | Input | Selected experts / chunk | VRAM cache ceiling | Peak allocated | Peak reserved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 GiB | 480p, 65 frames | 8 / 256 | 0 GiB | 2.61 GiB | 2.82 GiB |
| 8 GiB | 720p, 65 frames | 8 / 256 | 0 GiB | 5.78 GiB | 6.01 GiB |
| 24 GiB | 480p, 65 frames | 32 / 1024 | 11 GiB | 3.17 GiB | 3.87 GiB |
| 32 GiB | 480p, 65 frames | 32 / 1024 | 15 GiB | 3.17 GiB | 3.87 GiB |

All four cases returned finite tensors. The two smallest caps selected one-head-at-a-time routing. These checks cover one layer. For complete renders on physical desktop cards see the [4090 and 5090 results above](#magi-2-on-desktop-gpus).

### Reopening a sampler with cached weights

A separate [40-layer test](tests/results/int8-cache-reuse.json) on an RTX PRO 6000 Blackwell used a different set of synthetic input latents for each pass. Both passes ran 27,391 tokens with 128 experts per batch and 4,096 tokens per chunk. The second sampler reused 180 GiB of packed weights in RAM and 76 GiB in VRAM. It also inherited the list of byte ranges still needed from disk.

| INT8 ConvRot pass | Time | Storage reads | Peak CUDA allocation |
| --- | ---: | ---: | ---: |
| Fresh loader | 393.5 s | 451.1 GiB | 79.32 GiB |
| Same loader, new sampler | 170.5 s | 196.0 GiB | 79.33 GiB |

In this test, keeping the loader alive saved **223 seconds** on the first pass of another clip. Ordinary sampling already reuses the weights between steps of one clip. Both passes used two background file readers. They exclude text encoding, decoding and video export. Holding weights beyond the sampling stage also reduces memory for other models.

### Reading the next shard while the GPU works

In a [six-layer storage test](tests/results/int8-read-ahead.json), the wrapper ran real INT8 ConvRot layers 24–29 on synthetic 480p activations. Each pass began with cold files, 16 experts per batch, 512 tokens per chunk and no packed weight cache. Pinned transfers were enabled in every pass. The read-ahead runs also asked Linux to discard finished pages.

| Background file readers | Storage read | Elapsed | Peak allocated VRAM |
| ---: | ---: | ---: | ---: |
| 0 | 74.27 GiB | 107.37 s | 4.02 GiB |
| 2 | 74.55 GiB | 60.70 s | 5.27 GiB |
| 8 | 74.55 GiB | 50.68 s | 5.27 GiB |

These timings cover six uncached layers on one RTX PRO 6000 host. A full render also spends time on cached layers, prompt encoding and decoding. The wrapper selects one or two background readers on smaller Linux hosts. Eight readers require at least 16 available CPU cores, 48 GiB of GPU memory and 128 GiB of system memory available to the planner, including reusable packed caches.

**Repeatability.** With deterministic PyTorch operations enabled, every layer returned bit-for-bit identical values for synchronous transfers, pinned staging alone and pinned staging with eight file readers. With ordinary CUDA settings, even two passes with the same code and no file readers diverged by 0.130 relative L2 distance over six layers. A fixed seed alone does not guarantee identical frames across runs.

## Audio export check

For [ten INT8 ConvRot renders](tests/results/int8-audio-export.json), we saved the stereo waveform from ComfyUI before video export and compared it with the AAC track decoded from each published MP4. All ten aligned at zero sample offset. No samples exceeded full scale. The waveform correlation ranged from 0.99871 to 0.99956. Export changed the RMS level by less than 0.04 dB in every clip.

If a clip sounds quiet or artificial, listen to the decoder output before changing export settings. These measurements cover the export stage only. The clips use different prompts, so they cannot isolate the effect of transformer quantization on sound quality.
