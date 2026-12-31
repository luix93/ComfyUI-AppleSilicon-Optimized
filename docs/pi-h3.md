# pi-H3 1.5 for Apple Silicon

Start with [the short 480p template](../workflows/pi_h3_4step_spark.json)
in the template picker. For 768p, open [01 · 4 steps + Spark](../workflows/pi_h3/01%20pi-H3%20-%20768p%2010s%20-%204%20steps%20%2B%20Spark.json)
from [the comparison library](../workflows/pi_h3). Search for
**Apple Silicon · pi-H3 1.5** under **Apple Silicon → H3**. The node pack
includes the adapter loader, pi-Flow schedule, Spark Metal and DWD video decoder.
Use your regular ComfyUI instance.

## Choose a workflow

| Files | Scene | Settings |
|---|---|---|
| 01–04 | Your turn, 1344 × 768 | 243 frames, four or two steps, Spark on or off |
| 05–08 | Your turn, 864 × 480 | Same seed, motion prompt and step choices |
| 09 | Your turn, 1344 × 768 | 362 frames, two steps, Spark off |
| [Starter](../workflows/pi_h3_4step_spark.json) (formerly 10) and 11–14 | Desk, 864 × 480 | 124 frames, plain and structured prompt comparisons |
| 15–17 | Your turn, standard H3 | 20-step controls with Apple Silicon optimizations |

All examples use seed 812764035 and 24 fps. The 5, 10 and 15 second labels are approximate.
The workflows retain H3’s native frame counts. Edit the prompt and dimensions in the blue
conditioning node. The structured prompts separate the shots, dialogue and action in
`integrated_multimodal_description` from `overall_soundscape` and `non_diegetic_music`.
Leave both frame inputs empty for text-to-video.

**Four steps with Spark** is the suggested starting point on M5. Spark approximates attention
on the middle two steps and can change picture and sound. **Two steps with Spark off** gives
a faster draft. Both steps are protected, so enabling Spark there leaves all calls dense.
The switch controls the same 12.5% preset as H3 Acceleration · Simple. Temporal reuse
and token reduction are off. The [exact query cache](../benchmarks/m5-ultra-h3-131k.md)
operates independently on supported builds through 131,072 packed tokens.

## Models

Use a ComfyUI version with native MiniMax H3 support. The tested installation used
ComfyUI 0.50.0 and PyTorch 2.15.0. The pack ships code and workflows. Put the model
files under your regular ComfyUI model root.

| Folder | Tested file |
|---|---|
| `diffusion_models/Minimax-H3` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_fp16.safetensors` |
| `vae` | `minimax_h3_audio_vae_fp32.safetensors` |
| `loras` | [pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors) |
| `loras` | [pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors) |

Keep the adapter filenames intact. The node checks the root of `loras` first and
accepts one matching file in a subfolder. Only the selected step count needs its adapter.

## Wire a custom graph

1. Connect the FL2VA loader to **Apple Silicon · pi-H3 1.5**. Choose **4** or **2**.
   The node applies the corresponding DWD adapter at strength 1, video shift 12,
   audio shift 3 and the pi-Flow schedule with raw times 0–1 and final step scale 0.5.
2. Connect **model** to BasicGuider and **sigmas** to SamplerCustomAdvanced.
   Use Euler. The node already applies the selected attention preset.
3. Connect the sampler’s first **output** to both **pi-H3 DWD Decode** and **VAE Decode Audio**.
   DWD retrieves the frames produced on the final sampling pass. The video VAE remains
   connected to H3 conditioning. Join the decoded images and sound with CreateVideo.

The DWD decoder remembers the latest four sampling results in the current process.
If the result has expired, rerun the sampler. The original pi-H3 test graphs can use
the legacy adapter, scheduler and decoder names when ComfyUI-piFlow is absent.
Compatibility covers the tested H3 1.5 DWD adapters. Other piFlow models need their own loaders.

## Measured performance

These are earlier single-run timings for the 10-second motion scene on an M5 Ultra
with 256 GB. Each run included model loading through MP4 export in a fresh worker.
The 768p measurements use the increased query-cache limit. The earlier 480p scene fit
under the previous limit.

| Recipe | 480p | 768p |
|---|---:|---:|
| Four steps, full attention | 1m 33s | 7m 17s |
| Four steps, Spark 12.5% | 1m 20s | 5m 12s |
| Two steps, full attention | 58s | 3m 50s |
| Two steps, Spark enabled | 56s | 3m 50s |
| Standard H3, 20 steps with Spark | 5m 31s | 20m 56s |

The 768p sequence used 73,808 packed tokens. Spark handled 90 of 200 calls at four
steps and zero of 100 at two. The small two-step timing difference at 480p is run-to-run
variation. For integration verification, the 124-frame desk renders with four steps plus
Spark and two steps without Spark matched the earlier standalone MP4s byte for byte.
