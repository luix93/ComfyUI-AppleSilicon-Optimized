# MAGI-2 on the M5 Ultra · December 29, 2026

**Optimized BF16 finished the 65-frame canyon clip in 9m 27.1s, down from 12m 08.9s.** The 50% spatial INT8 preset took 6m 03.6s. The choice changes the picture and sound.

[Spark test and matched controls](../integrations/magi2/SPARK.md) · [Setup and workflow guide](../integrations/magi2/README.md) · [Before and after CSV](../integrations/magi2/results/comparisons.csv) · [Run records](../integrations/magi2/results/runs.json) · [Per-step timings](../integrations/magi2/results/timings.csv)

## Vanilla Mac baseline

Here **vanilla** means the Apple Silicon streaming wrapper with all optional MAGI-2 accelerators off. It uses PyTorch BF16 attention and BF16 expert and linear inputs. The wrapper supplies MPS compatibility, INT4 ConvRot weight decoding, grouped computation and SSD streaming. The same Apple Silicon pack was available in both environments. These are measurements of the optional MAGI-2 paths within that setup. An unmodified upstream ComfyUI result is unavailable.

Each row uses the same canyon prompt and seed 42, checkpoint, Qwen3.5 27B Q4_K_M encoder, video and audio decoders, dimensions, frame rate and step count as its reference. A five-second request produces 65 frames at 12.5 fps, or 5.2 seconds. Every run starts with an empty model cache, evaluates 40 layers on all 16 steps, and reports zero swap-out.

| Workflow and mode | Size | Before, vanilla | After | Speedup | Saved | Peak after, GiB | Output vs vanilla |
|---|---|---:|---:|---:|---:|---:|---|
| 15 · Full BF16 | 896 × 512 | 728.94 s | **567.08 s** | 1.29× | 161.86 s | 181.00 | Raw tensors and media match |
| 16 · Spatial 50% INT8 | 896 × 512 | 728.94 s | **363.61 s** | 2.00× | 365.33 s | 181.64 | Approximate |
| 04 · Dense INT8 | 896 × 512 | 728.94 s | **424.21 s** | 1.72× | 304.73 s | 185.41 | Approximate |
| 03 · Spatial 37.5% INT8 | 896 × 512 | 728.94 s | **363.26 s** | 2.01× | 365.68 s | 185.30 | Approximate |
| 02 · Spatial 12.5% INT8 | 896 × 512 | 728.94 s | **330.88 s** | 2.20× | 398.06 s | 185.40 | Approximate |
| 12 · Spatiotemporal 40% INT8 | 640 × 352 | 354.47 s | **222.72 s** | 1.59× | 131.76 s | 183.26 | Approximate |
| 09 · Dense INT8, seed reset to 42 | 640 × 352 | 354.47 s | **235.42 s** | 1.51× | 119.05 s | 183.76 | Approximate |

**Reproduce the exact pair with 14 and 15.** The sampler went from 715.521 s to 552.866 s. The elapsed reduction was 22.21%. Both runs used a 156 GiB requested cache, 64 experts per batch and 2,048-token base chunks. The optimized projections batch compatible chunks internally. The [before and after check](../integrations/magi2/results/proofs/BF16-Round2-896-vs-Control896.json) matched the prompt, each step’s input and predicted velocity for both audio and video, and both final tensors. H.264 and AAC packets, timestamps and decoded values matched. MP4 metadata may differ.

The first optimized BF16 revision took 594.538 s. That intermediate result saved 134.404 s over vanilla. The current build saved a further 27.460 s. An independent earlier [native recording](../integrations/magi2/results/proofs/Control896-comparison.json) took 738.450 s with matching output. The table uses the 728.942 s instrumented control.

**For faster previews**, workflow 16 uses the same 156 GiB requested cache, 8,192-token chunks and spatial INT8. It took 377.856 s before the shared BF16 and FP32 changes and 363.612 s after. [All sampler records and media](../integrations/magi2/results/proofs/Warrior-Shared50-verified.json) matched that 50% control. The other INT8 rows are earlier full runs with a 164 GiB requested cache and 8,192-token chunks. The planner granted 159.53 GiB, compared with 155.53 GiB in the vanilla runs. These are whole-workflow comparisons, including configuration changes. The rows do not isolate the cost of the attention kernel. For 640 × 352, use 05 as the reference. Set 09 to seed 42 for its measured dense pair. Its shipped seed is 370.

## Breakwater at 896 × 512 for 10 seconds

These comparisons use each preset’s own earlier recording. **No vanilla Breakwater timing was recorded.** Workflow 17 supplies the matching switches-off reference for future use. All timed takes use seed 370, 125 native frames, 16 passes and a 150 GiB cache ceiling. The RIFE column reports the separate interpolation of each earlier take. Its source video and audio match the optimized render.

| Workflow and mode | Earlier same preset | After | Speedup | Saved | Peak after, GiB | RIFE 25 fps |
|---|---:|---:|---:|---:|---:|---:|
| 18 · Full BF16 | 1410.217 s | **1327.975 s** | 1.06× | 82.242 s | 179.18 | 3.204 s |
| 19 · Dense INT8 | 975.944 s | **952.830 s** | 1.02× | 23.114 s | 179.91 | 3.177 s |
| 20 · Spatial 50% INT8 | 813.098 s | **783.524 s** | 1.04× | 29.574 s | 182.16 | 3.201 s |
| 21 · Spatial 12.5% INT8 | 632.634 s | **587.892 s** | 1.08× | 44.742 s | 181.27 | 3.688 s |

Each accelerated take matched its own earlier compressed streams, clocks and decoded samples. Two fresh controls also recorded the raw sampler tensors. [BF16](../integrations/magi2/results/proofs/Breakwater-Round2-vs-Breakwater-Revised.json) went from 1,416.835 to 1,327.975 s and [50%](../integrations/magi2/results/proofs/Breakwater-Shared50-verified.json) went from 823.510 to 783.524 s. All 18 records matched within each pair. The [dense](../integrations/magi2/results/proofs/Breakwater-SharedDense-verified.json) and [12.5%](../integrations/magi2/results/proofs/Breakwater-Shared12-verified.json) comparisons cover media only. Incomplete runs are excluded.

[Frame measurements](../integrations/magi2/results/Four-frames.csv) and [agreement summary](../integrations/magi2/results/Four-agreement.json) cover 121 frames before the cut to black. Dense INT8 stayed closest to BF16 on average. Spatial 50% reduced the mean absolute luma difference from BF16 by 55% relative to 12.5%. The flash crossed the selected brightness threshold at 8.88 s for BF16, dense and 50%, and 9.20 s for 12.5%. Frame agreement on this seed does not predict quality on a different scene.

## Timing scope and other workflows

The machine has an 80-core M5 Ultra, 256 GiB of unified memory, macOS 27.0.1, PyTorch 2.15.0 and ComfyUI `cf82f2ac`. Wall time starts when a ready server receives the prompt and ends after the native MP4 is saved. It includes text encoding, weight reads, sampling, decode, export and any in-run tracing. It excludes server startup, separate interpolation, trimming, sound editing and verification. Each time is one recorded job. Peaks are sampled process footprints. Speedup is before divided by after. Exactness is specific to the measured inputs and versions.

- Workflow 13 took 1,514.382 s for a 20-second request at 12.5 fps. It produces the original model output before trimming and sound editing.
- Workflow 26 generated the 25 fps Breakwater variant with seed 371 in 1,442.158 s. It uses a different seed and workload from the 12.5 fps comparison.
- Workflow 22 was checked on three full layers at 115,737 tokens. There is no full 20-second BF16 timing. Workflow 25 combines native saving and RIFE in one graph and has no end-to-end timing.
- The [expert overlap experiment](../integrations/magi2/results/proofs/BF16-Queue-896-verified.json) reproduced the BF16 output but took 578.058 s. It remains separate in 27. Use 15 for the faster measured path.
