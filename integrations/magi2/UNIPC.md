# MAGI-2 UniPC2 on the M5 Ultra

Open **Workflows → 00 MAGI-2** and choose **30** for LogSNR. To try Shifted, select `unipc2_bh2_shifted` in that graph or add **31** with the [installer](README.md#install-on-another-copy-of-comfyui) using `--only 31`. Both graphs use eight steps. To change an existing graph, set **sampler_name** and **steps** on its **MAGI-2 Sampler**. Keep the seed fixed for a comparison. Workflow **28** is the 16-step Euler reference.

| Workflow | sampler_name | Time points | Model calls |
|---|---|---|---:|
| 28 | `euler` | Native video and audio grids | 16 |
| 30 | `unipc2_bh2_logsnr` | Interior points equally spaced in log-SNR | 8 |
| 31 | `unipc2_bh2_shifted` | Native video and audio grids at the selected step count | 8 |

Older graphs that omit the optional selector still use Euler. Selecting a solver leaves the step count alone. The UniPC2 modes predict and correct each trajectory with the previous estimate and the current evaluation. Both keep independent history for audio and video. They need no extra transformer calls, new weights or LoRA. The different solver and noise schedule can change motion, detail and sound at the same seed.

## Breakwater measurements

One run per setting on the same M5 Ultra. Times run from submission through MP4 completion and exclude server startup. Both new runs used separate ComfyUI workers. The original Euler file and timing were reused after checksum verification. The graph inputs match apart from step count, sampler choice and output name. Small time differences between the two new runs are inconclusive.

| Mode | Prompt to MP4 | Sampling | Warm step¹ | Time saved | Speedup | Peak² |
|---|---:|---:|---:|---:|---:|---:|
| Euler · 16 | 9m 53.1s | 572.84 s | 35.0 s | Baseline | 1.00× | 181.0 GiB |
| LogSNR · 8 | 5m 04.5s | 284.56 s | 33.3 s | 288.6 s (48.7%) | 1.95× | 183.2 GiB |
| Shifted · 8 | 4m 59.0s | 279.38 s | 33.1 s | 294.1 s (49.6%) | 1.98× | 181.7 GiB |

¹ Median excluding the first step. ² Peak sampled process footprint in unified memory.

All three runs used seed **370**, 896 × 512 pixels, ten seconds at 12.5 fps, 125 native frames and 44.1 kHz stereo. The same INT4 ConvRot model, Qwen3.5-27B-Q4_K_M encoder, Turbo video decoder and EAR audio decoder ran with residual reuse disabled. The Metal cache retained 149.53 GiB of packed weights per run. Each worker used shared M5 kernels, INT8 expert activations and INT8 projections.

[**Spark at 12.5%**](SPARK.md) evaluated 112 of 896 video tiles in full per head and query block. It preserved all 1,039 text and audio queries. The trace shows Spark on layers 2–37 and dense INT8 on 0, 1, 38 and 39 at every step. Each eight-step clip executed 288 Spark and 32 dense layer calls, half the 16-step count. There was no frame interpolation.

## Comparing the outputs

All 125 timestamps line up. The averages below use the first 121 frames (9.68 seconds), excluding the final cut to black. Higher luma SSIM and lower mean absolute luma difference indicate a closer pixel match. These measures are sensitive to shifts in pose, light and camera movement. Judge visual quality and audio by watching the clips.

| Pair | Luma SSIM | Mean absolute luma difference (8-bit) |
|---|---:|---:|
| Euler vs LogSNR | 0.8496 | 8.42 |
| Euler vs Shifted | 0.8130 | 11.09 |
| LogSNR vs Shifted | 0.7986 | 11.76 |

Watch the warrior at 4.00 s. The Shifted take throws him almost horizontally over the bridge. Euler and LogSNR keep one leg down. At 8.96 s the axe silhouette is clearest in Shifted. LogSNR gives the closest match to Euler across the clip.

[Prompt-to-MP4 timings and hashes](results/unipc/Timings.csv) · [Per-step times](results/unipc/Steps.csv) · [Per-frame comparisons](results/unipc/Frame-by-frame.csv) · [Reference checks](results/unipc/parity.json)

## Implementation and tests

The implementation follows the paired [BH2 solver](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/a79a0ca5eb4339a11a14d3ae09f01cd1c369d10e/backend/unipc_rf.py) and [audio schedule](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/a79a0ca5eb4339a11a14d3ae09f01cd1c369d10e/backend/pipeline.py#L1222-L1230) from alisson-anjos/MAGI-2-ComfyUI, commit `a79a0ca5`. For this model, the shifts are 7 for video and 3 for audio. LogSNR reconstructs the audio times from the rounded video points on CPU. Shifted evaluates both native schedules directly. The new state is local to each sample. First-frame conditioning still restores the clean frame after every update.

All 600 audio and video grids through 100 steps matched the pinned reference. With synthetic trajectories, 636 solver updates on CPU and 636 on MPS matched the respective reference tensors bit for bit. These checks cover the reference solver math. The two schedules produce different videos from each other and from Euler.

Run `python3 -B verify_package.py` from this package to check the records. To test the solver without loading the model, use ComfyUI’s Python environment in `custom_nodes/ComfyUI-MAGI2Wrapper` and run `python -B -m unittest discover -s tests -p test_unipc.py`.
