# Model files for the seven Apple Silicon workflows

Choose a workflow by its original number. Download only the files for that number
and keep the paths relative to your ComfyUI model directory. The [installer](README.md)
checks the sizes and tensor counts in the [manifest](manifest.json). Use the
optional SHA-256 check to verify complete file contents.

The four starting graphs use 26 files (109.58 GiB). All seven use 29 files
(149.74 GiB). Model weights are separate. Links point to the revisions used for
the measurements. Check each publisher’s terms before downloading.
For the other benchmark inputs, see the [December 29 inventory](../../benchmarks/data/comfy050-inventory-dec29.json).

| Path | GiB | Source | Used in |
|---|---:|---|---|
| `clip_vision/clip_vision_h.safetensors` | 1.177 | [Comfy-Org/Wan-2.1](https://huggingface.co/Comfy-Org/Wan-2.1/blob/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/clip_vision/clip_vision_h.safetensors) | 15 |
| `diffusion_models/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors` | 3.728 | [kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/blob/5e70a96166b13154cad9f773d1fc3d66a27f3946/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors) | 01 |
| `diffusion_models/Minimax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 19.530 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | 13 |
| `diffusion_models/Minimax-H3/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 19.530 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | 11, 12 |
| `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` | 19.539 | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors) | 06 |
| `diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors` | 19.091 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors) | 05, 06 |
| `diffusion_models/wan_2.1_idv2v_int8_convrot.safetensors` | 18.819 | [Kijai/Wan_ID_V2V_comfy](https://huggingface.co/Kijai/Wan_ID_V2V_comfy/blob/72a0683760887daf321a15ffe1d0ffe186ec9fbe/wan_2.1_idv2v_int8_convrot.safetensors) | 15 |
| `embeddings/marigold_v2_albedo_conditioning.safetensors` | 0.002 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/embeddings/marigold_v2_albedo_conditioning.safetensors) | 05, 06 |
| `embeddings/marigold_v2_depth_conditioning.safetensors` | 0.002 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/embeddings/marigold_v2_depth_conditioning.safetensors) | 05, 06 |
| `embeddings/marigold_v2_normals_conditioning.safetensors` | 0.002 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/embeddings/marigold_v2_normals_conditioning.safetensors) | 05, 06 |
| `latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors` | 0.643 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors) | 11, 12 |
| `loras/comfy_tatami_ao.safetensors` | 1.587 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/loras/comfy_tatami_ao.safetensors) | 05, 06 |
| `loras/comfy_tatami_basecolor.safetensors` | 1.587 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/loras/comfy_tatami_basecolor.safetensors) | 05, 06 |
| `loras/comfy_tatami_height.safetensors` | 1.587 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/loras/comfy_tatami_height.safetensors) | 05, 06 |
| `loras/comfy_tatami_normal.safetensors` | 1.587 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/loras/comfy_tatami_normal.safetensors) | 05, 06 |
| `loras/comfy_tatami_roughness.safetensors` | 1.587 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/loras/comfy_tatami_roughness.safetensors) | 05, 06 |
| `loras/h3_character_swap_v1.5.safetensors` | 0.144 | [akatz-ai/MiniMax-H3-Character-Swap-LoRA](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA/blob/2bc2ba34ec8b9f5bee7bddf33aa1522b8534a60f/h3_character_swap_v1.5.safetensors) | 11, 12 |
| `loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` | 0.687 | [Kijai/WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors) | 15 |
| `loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | 1.822 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors) | 11, 12 |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 25.277 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) | 06, 11, 12, 13 |
| `text_encoders/umt5_xxl_int8_convrot.safetensors` | 6.281 | [Winnougan/Wan2.2-INT8-Convrot](https://huggingface.co/Winnougan/Wan2.2-INT8-Convrot/blob/eb9b397a8df4462bea32903f84264ef26696a454/umt5_xxl_int8_convrot.safetensors) | 15 |
| `vae/Wan2_1_VAE_bf16.safetensors` | 0.236 | [Kijai/WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Wan2_1_VAE_bf16.safetensors) | 15 |
| `vae/ae.safetensors` | 0.312 | [Comfy-Org/Z-Image-Turbo](https://huggingface.co/Comfy-Org/Z-Image-Turbo/blob/6fc90a3b1b653e935a0d175e260736de25b84df5/split_files/vae/ae.safetensors) | 01 |
| `vae/marigold_v2_albedo_vae.safetensors` | 0.236 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/vae/marigold_v2_albedo_vae.safetensors) | 05, 06 |
| `vae/marigold_v2_depth_log_stage2_vae.safetensors` | 0.236 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/vae/marigold_v2_depth_log_stage2_vae.safetensors) | 05, 06 |
| `vae/marigold_v2_normals_vae.safetensors` | 0.236 | [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami/blob/a32e5585734d3a035c158358dc3cf526247edd4b/vae/marigold_v2_normals_vae.safetensors) | 05, 06 |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.564 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_audio_vae_fp32.safetensors) | 11, 12, 13 |
| `vae/minimax_h3_image_vae_fp16.safetensors` | 1.088 | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2/vae/minimax_h3_image_vae_fp16.safetensors) | 06 |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2.618 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_video_vae_int8_convrot.safetensors) | 11, 12, 13 |

## Wan text encoder

The tested UMT5 checkpoint is 6,743,849,737 bytes and uses an FP16 token embedding with INT8 transformer weights. The local digest matches the [Winnougan release](https://huggingface.co/Winnougan/Wan2.2-INT8-Convrot/blob/eb9b397a8df4462bea32903f84264ef26696a454/umt5_xxl_int8_convrot.safetensors). The [Comfy-Org alternative](https://huggingface.co/Comfy-Org/Wan-2.1/blob/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/text_encoders/umt5_xxl_int8_convrot.safetensors) is 5,690,749,617 bytes. It was not substituted in this benchmark. The strict file checker will flag it. A different encoder can change timing and output. If using a different build, select it explicitly in the CLIP Loader node and compare it separately.
