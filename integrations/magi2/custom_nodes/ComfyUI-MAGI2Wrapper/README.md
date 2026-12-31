# ComfyUI-MAGI2Wrapper

**Mac users** · Use the [Apple Silicon guide](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/integrations/magi2/README.md) to install and update the M5 Ultra port. The following reference describes the upstream GPU wrapper. Its original workflows and media remain upstream.

Run [Sand AI’s full 482B MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on one GPU with weights streamed from a local SSD. The nodes generate video and stereo audio together from a prompt or a first frame. The sampler reads packed experts directly, so you can keep the smaller checkpoint on disk.

**Experimental release.** All four checkpoints are complete. All 164 shard checksums have been checked against Hugging Face. Each format has passed a real mixture-of-experts layer test in this wrapper. All four formats have completed 16-step ComfyUI renders with sound.

[Text to video workflow](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/t2v.json) · [Image to video workflow](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/i2v.json) · [INT4 weights](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)

[Desktop GPU render times, settings and MP4s](BENCHMARKS.md)

## Sample renders

[Original sample gallery and prompts](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/README.md#sample-renders) · [Apple Silicon results](https://github.com/luix93/ComfyUI-AppleSilicon-Optimized/blob/main/integrations/magi2/BENCHMARKS.md)

## Get started

Use a recent ComfyUI with the built-in Create Video and Save Video nodes, CUDA PyTorch 2.8+ and a BF16-capable NVIDIA GPU. Use the Python environment that runs ComfyUI. The prompt encoder was tested with Transformers 5.17.0. Use a separate ComfyUI environment if other extensions require an older release.

From your ComfyUI directory, run

```bash
git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper custom_nodes/ComfyUI-MAGI2Wrapper
python -m pip install -r custom_nodes/ComfyUI-MAGI2Wrapper/requirements.txt
python custom_nodes/ComfyUI-MAGI2Wrapper/download.py --format int4 --i2v --dry-run
```

The last command checks sizes using Hub metadata only. **Remove `--dry-run` to download** the files. The example setup takes **304.28 GB**. Add `--text-encoder q4_k_m` for a **265.45 GB** setup using the smaller Qwen3.5-27B GGUF. Omit `--i2v` if you only need text to video. Use `--components-only` if you already have the transformer. You can put the models on another SSD with `--models-dir` and register the same directory as `magi2` in ComfyUI's extra model paths.

Restart ComfyUI and open **Workflow → Browse Workflow Templates**. Find ComfyUI-MAGI2Wrapper under custom nodes, or drag [t2v.json](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/t2v.json) or [i2v.json](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/i2v.json) onto the canvas. For the included image-to-video example, save [aviator.png](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/media/aviator.png) in `ComfyUI/input` or upload it in Load Image. If you choose a different photo, update the prompt. The encoder center-crops to the chosen aspect ratio. Match its dimensions to the sampler. Describe motion, camera movement and sound in the prompt. Save Video writes an MP4 under `output/video/MAGI-2`. For the HTTP API, use [t2v_api.json](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/api/t2v_api.json) or [i2v_api.json](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/api/i2v_api.json) as the `prompt` object.

To use an external SSD, set `--models-dir` to the parent folder containing your checkpoints and add that same folder to `extra_model_paths.yaml`. For example

```yaml
video_models:
    base_path: /mnt/ssd/
    magi2: models/magi2/
```

Local symlinks work too. The first-frame encoder uses the original `Wan2.2_VAE.pth`. A renamed safetensors file will not work.

## Model files

Pick **one** transformer, keep its original filenames and select its folder in MAGI-2 Load Model. Sizes cover all 41 transformer shards in decimal GB. The shared text encoder and decoders add 56.61 GB. The optional first-frame encoder adds 2.82 GB.

| Download | Disk | Download flag |
| --- | ---: | --- |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | 244.85 GB | `--format int4` |
| [NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) | 272.25 GB | `--format nvfp4` |
| [W4A8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot) | 274.98 GB | `--format w4a8` |
| [INT8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT8-ConvRot) | 485.84 GB | `--format int8` |
| [Official BF16](https://huggingface.co/sand-ai/MAGI-2) | 965.09 GB | `--format bf16` |

For manual installation, use this layout under `ComfyUI/models/magi2/`.

```text
MAGI-2-INT4-ConvRot/
    model.safetensors.index.json
    model-00001-of-00041.safetensors   (all 41 shards)
    audio_latent_stats.safetensors
text_encoder/                        (Qwen3.5-27B weights, index, configs and tokenizer)
turbo_vae/                           (model.safetensors and config.json)
ear_vae.pyt
Wan2.2_VAE.pth                       (first-frame input only)
```

The auxiliary models are [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), [Turbo-VAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED), [EAR VAE 44 kHz](https://huggingface.co/earlab/EAR_VAE/blob/main/pretrained_weight/ear_vae_44k.pyt) and [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth).

## Smaller prompt encoders

**MAGI-2 Text Encode** accepts multiple formats of the same Qwen3.5-27B model. Its **auto** option looks in `models/magi2` and ComfyUI's `text_encoders` paths. It prefers a complete `text_encoder` directory, then the first complete checkpoint sorted by name. Select a filename or folder to override it. The node detects the format and unpacks a single decoder layer at a time. MAGI-2 needs the 5,120 channels from layer 61. Smaller Qwen models have incompatible features.

| Existing Qwen3.5-27B checkpoint | Size | Installer option | Cosine vs BF16 |
| --- | ---: | --- | ---: |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 16.74 GB | `--text-encoder q4_k_m` | 0.99722 |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 19.61 GB | `--text-encoder q5_k_m` | Untested |
| [QuantTrio AWQ](https://huggingface.co/QuantTrio/Qwen3.5-27B-AWQ) | 21.88 GB | `--text-encoder awq` | 0.98280 |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 22.45 GB | `--text-encoder q6_k` | Untested |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 28.60 GB | `--text-encoder q8_0` | 0.99984 |
| [Qwen GPTQ Int4](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) | 30.26 GB | `--text-encoder gptq` | 0.99308 |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen3.5-27B-FP8) | 30.89 GB | `--text-encoder fp8` | 0.99922 |
| [Qwen BF16](https://huggingface.co/Qwen/Qwen3.5-27B) | 55.59 GB | `--text-encoder bf16` (default) | 1.00000 |

Add the installer option to the command above, or add `--text-only` to change the encoder without downloading the other components. Use `--text-encoder skip` if you already have one. For each safetensors version, keep the full Hub directory together. For GGUF, use the original `Qwen3.5-27B-*.gguf` filename. Split GGUF files and vision projector files are unsupported. For offline use, run `download.py --tokenizer-only` while connected. The node can also fetch just the official tokenizer, template and configuration on first use if missing. The wrapper never downloads model weights on prompt execution.

**Choose Q4_K_M for a compact setup** or **Q8_0 for the closest match** among the quantized encoders we tested. Q4_K_M also completed 16-step video generation in the duel and tango examples. For GPTQ, update the wrapper to pick up the fix for the official checkpoint’s symmetric zero points.

The [ComfyUI encoder test](tests/results/qwen-encoder-qa.json) compares layer 61 features on the [fox prompt](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/e093f1b49c65b4f7d4815b853353ff83f4f43640/examples/media/fox-api.json) with BF16. Each tested model produced 101 × 5,120 finite values under a 6 GiB PyTorch cap. The table shows cosine similarity across all features. AWQ varied most, with one token at 0.436. The test covers one prompt and cannot establish video quality.

## Working with limited VRAM

The examples start at **640 × 352, 12.5 fps, 5 seconds and 16 steps**. This resolution is experimental. Sand AI’s 16:9 presets use 896 × 512 and 1280 × 720. Both dimensions must be multiples of 16. The VAE frame grid rounds this example up to 65 frames (5.2 seconds). A single step can test the pipeline but cannot establish visual quality.

**Automatic memory settings.** New Block Swap nodes choose limits per clip using free RAM, available VRAM, the PyTorch allocator limit and the number of video, audio and prompt tokens. You can also leave Block Swap disconnected for automatic settings. Search the console for `MAGI-2 planned` to see the selected values. Even when loading a workflow exported on a server, the wrapper can lower the requested sizes. It keeps the resolution, duration, frame rate and step count you selected. A long clip can still exceed the memory needed for the activations alone.

- **Experts per batch** and **token chunk** use `0` for automatic selection. Positive numbers set upper limits. For tight memory, try 8 experts and 256 tokens, then 4 experts and 128 tokens.
- **RAM cache** and **VRAM cache** use `-1` for automatic selection, `0` to disable each cache and positive numbers to cap it in GiB. Existing workflows with zeros still disable those caches. The OS may keep file pages in RAM independently. The sampler leaves the VRAM cache off below 13 GiB of available GPU memory and checks host memory before each insertion. The cache holds packed weights until sampling ends by default.
- **Keep cache** on Load Model is off by default. On a dedicated machine, set one or both cache sizes in Block Swap, enable `keep_cache` and queue another prompt using the same loader. A `MAGI-2 reusing` message shows how much survived. The planner leaves an extra 4 GiB of VRAM headroom when retaining weights. These allocations remain in use during decoding and between prompts, outside ComfyUI’s model offloading system. Leave room for both decoders and the next text encode. Clear ComfyUI's node output cache or restart ComfyUI to release them. The wrapper discards the cache after a sampling error or if a shard, device or swap setting changes.
- **Prefetch** overlaps expert transfers with computation and, on Linux, reads ahead into the OS file cache when RAM permits. If the driver cannot allocate pinned host memory, the sampler falls back to ordinary transfers. Turn it off to reduce pinned RAM and background reads.
- **Fast grouped multiplication** uses Triton when available and falls back to PyTorch. The experimental INT8 path can apply row scales after accumulation. BF16 rounding may change the result for a given seed. Disable this option to use the PyTorch reference path. No separate FlashAttention build is required.
- **Decode** uses temporal windows and overlapping spatial tiles. Lower tile size to 256 if decoding runs out of memory. Setting it to 0 requests full-frame decoding. If the decoder runs out of GPU memory it automatically retries smaller tiles.
- If memory is still tight, reduce duration or resolution. Text encoding, sampling and decoding run separately. Only the small conditioning and latent tensors pass between stages.

**Disk speed matters.** Different tokens use different experts. A full denoising step can read nearly all 245 GB of the INT4 checkpoint. Sixteen cold passes can transfer about 3.9 TB. An NVMe drive and spare system RAM for the filesystem cache help. The wrapper keeps weights packed during transfer and performs matrix multiplication in BF16. The format names describe checkpoint storage. In particular, W4A8 does not force 8-bit activations here. No native FP4 hardware is needed to read the NVFP4 files.

On Linux, look for `ComfyUI read` after each step in the console. The first number counts data read from storage by the whole ComfyUI process, excluding RAM cache hits. The GB/s figure averages those reads over the step including GPU compute. Compare later steps after the cache fills. Other work in the same process can affect the count.

## What has been tested

The following **single-step memory tests** ran all 40 transformer layers and exported video and stereo sound through ComfyUI on one RTX PRO 6000 Blackwell 96 GB. The PyTorch allocator had a software limit. Both tests used NVFP4 at 12.5 fps, 65 frames, 8 experts per batch, 256 tokens per chunk, a 256 px decode tile, prefetch on and both caches off.

| T2V test | Allocator limit | Allocated peak | Reserved peak | Sampled GPU process peak | Denoising | ComfyUI total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [848 × 480](tests/results/nvfp4-480p-memory.json) | 5 GiB | 2.65 GiB | 3.78 GiB | **4.51 GiB** | 145 s | 166 s |
| [1280 × 720](tests/results/nvfp4-720p-memory.json) | 8 GiB | 5.83 GiB | 6.92 GiB | **7.66 GiB** | 194 s | 224 s |

Process memory was sampled every 50 ms. At 720p the observed peak left only 350 MiB below 8 GiB. Actual desktop and driver overhead can consume that margin. Start with 480p on an 8 GB card. Full 16-step generation on physical 6 GB and 8 GB cards remains unverified.

A [40-layer image-to-video run](tests/results/int4-i2v-smoke.json) used ComfyUI 0.50.0, PyTorch 2.11.0+cu130 and the INT4 ConvRot checkpoint on one RTX PRO 6000 Blackwell Server Edition. The run limited the PyTorch CUDA allocator to 8 GiB. It completed the first-frame encoder, Qwen, all transformer layers, both decoders and MP4 export in 199 seconds. The MP4 contains 65 frames at 640 × 352, 12.5 fps and 44.1 kHz stereo audio.

This was a **one-step pipeline check**. It produced blurry frames, as expected at one step. The allocator reserved up to 6.62 GiB and sampled GPU process memory peaked at 7.36 GiB. A software cap on a 96 GB GPU does not establish performance or compatibility on a physical 8 GB card.

## Credits and terms

This independent wrapper adapts [Sand AI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for single-device inference with streamed weights, attention sinks, tiled codecs and ComfyUI nodes. The separate configuration, loader, sampler and decode nodes follow the approach of [Kijai’s WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper). The quantization layouts follow [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen).

MAGI-2 is for **non-commercial use** under the [MAGI Model Community License](LICENSE). Downloading or using the covered materials binds you to its restrictions, acceptable use policy, disclaimers and liability limits. Commercial use requires separate authorization from Sand AI. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY_LICENSES.md). Auxiliary models have separate terms.

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
