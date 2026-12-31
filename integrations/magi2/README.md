# MAGI-2 for the M5 Ultra

On a Mac with the companion installed, open **Workflows → 00 MAGI-2**. The four starting examples cover different tasks.

| Open | Use it for |
|---|---|
| **15** | Optimized BF16 full attention. The 65-frame Canyon run matched the Mac reference. |
| **25** | Generate with spatial INT8 and save both a native video and a 25 fps RIFE export. |
| **28** | Breakwater at 896 × 512 with 16 Euler steps and Spark 12.5%. |
| **30** | The same shot with eight UniPC2 LogSNR steps. This was the closer of the two eight-step takes to Euler. |

For Shifted, switch **sampler_name** to `unipc2_bh2_shifted` on **30** or install **31**. Keep **steps** at eight. Older workflows default to Euler. The examples save under `video/MAGI-2` in the output folder. [Solver notes and timings](UNIPC.md)

The [MAGI agreement](LICENSE) includes use, commercial use, training and redistribution restrictions. Review the [notice](NOTICE) and [modified file list](MODIFIED.md) before use or redistribution.

[Spark attention and measurements](SPARK.md) · [Before and after timings](BENCHMARKS.md) · [Comparison CSV](results/comparisons.csv) · [Step timings](results/timings.csv) · [Workflow files](workflows/) · [API graphs](api/)

## Full workflow library

Use `--only 28 30 31` to add individual graphs or `--all-workflows` for all 28 graphs with custom Metal nodes. Keep the same flags for the preview and installation. Existing workflows are left in place.

| I want to… | Open | What to expect |
|---|---|---|
| Compare vanilla and optimized BF16 | **14 → 15** | Same 896 × 512 canyon prompt, seed 42, 65 frames, 16 steps. **728.94 → 567.08 s**. All recorded sampler states, video and audio matched. |
| Try a faster version of that shot | **16** | 50% spatial INT8 in **363.61 s**. Both video and audio can differ from BF16. |
| Compare the four Breakwater takes | **18 / 19 / 20 / 21** | Full BF16, dense INT8, 50% and 12.5% spatial INT8. Same 10 seconds, 896 × 512, seed 370. **17** is the untimed vanilla control. |
| Try Spark on the same Breakwater shot | **28** | 12.5% Spark, rank 64. Turn off the Spark node to return to dense INT8 with the same seed. |
| Try a higher Spark budget | **29** | Canyon at 17.5%, seed 42. Tested on saved attention inputs. This preset has no full-clip timing. |
| Compare two 8-step samplers | **30 / 31** | UniPC2 BH2 LogSNR and Shifted. Both use Breakwater, seed 370, 896 × 512 and Spark at 12.5%. |
| Save native and interpolated video together | **25** | Saves both MP4s using one sampler and one decode. Uses the general interpolation branch. RIFE can blend across a hard cut. The combined graph has no separate timing. |
| Generate 25 fps directly | **26** | Native generation, seed 371. The measured run took 1,442.158 s. |
| Try a longer clip | **13 / 22** | 13 is the measured 20-second INT8 workflow. 22 is experimental long BF16, checked on [three full layers](results/checks/long-layers.json) only. |
| Explore the original presets | **01–04, 06–12** | 01 and 09 are dense 640, 02–04 are 896 variants, 06–08 target repeated prompts, 10 enables residual reuse, 11 changes the seed, 12 uses temporal tiles. |
| Revisit expert overlap | **27** | Experimental. It matched 15 but took 11.0 s longer. Leave this option off for normal use. |

**Vanilla** uses the Mac streaming wrapper and INT4 ConvRot weights with the optional MAGI-2 accelerators off. Unmodified upstream ComfyUI has no measured baseline here. The 10-second before/after table uses each preset’s own previous run. Timings are from recorded prompt-to-MP4 runs on this Mac. They exclude server startup and subsequent RIFE work.

## Changing a graph

Start from a copy and change the prompt in **MAGI-2 Text Encode**. Keep the seed fixed and use a fresh server cache if you want to compare runs. The clips use synchronized audio. A five-second request at 12.5 fps yields 65 native frames. Dense INT8 keeps every valid attention key. The 50% and 12.5% settings keep that fraction of video tiles at full detail in the 36 inner layers and use summaries for the rest. Audio, text and the four outer layers keep dense attention. Only 10 opts into skipping work by reusing residuals.

- Connect **Block Swap → M5 Ultra BF16 → Model Loader** to use full BF16. Keep 64 experts per batch, 2,048-token chunks and fast grouped multiplication. Turn the three switches off for the reference. For 22, insert **Long BF16** after the enabled BF16 node. Its second switch controls bounded projections.
- Connect **Block Swap → Metal options (M5) → Accelerate existing INT8 → Model Loader** for the shared BF16 and FP32 optimizations in 16 and 19–21. The last selector needs INT8 attention, experts and linear on, reuse off, 64 experts, fast grouped multiplication and 2,048 or 8,192 tokens. Disable that selector to compare against the earlier INT8 implementation.
- In **28–31**, place **Spark attention (M5 Ultra)** after **Accelerate existing INT8** and before **Load transformer**. Leave **video_tiles** off. Change **tile_percent** on Spark itself. Each run recomputes the groups using that shot’s content. See the [usage and comparison notes](SPARK.md).
- The cache settings target a **256 GiB** Mac. The GPU and CPU share physical memory. The planner can reduce the requested cache to make room for the rest of the job. Keep the model SSD attached. High transfer volumes are expected even when there is no swap-out.
- The BF16 kernels check the M5 Ultra, macOS 27.0.1, PyTorch 2.15.0 build `d0f2af8b`, MPS and source hashes. A build mismatch can keep the incoming settings and log a warning. A graph opening successfully alone does not establish which kernels executed.

## Install on another copy of ComfyUI

The compatibility check covered ComfyUI [0.50.0 at `507b5830`](https://github.com/Comfy-Org/ComfyUI/commit/507b58302b1a4c466d64be50aca5173c88c30da6). The timed environment used ComfyUI `cf82f2ac`, the Apple Silicon optimization pack, an MPS-enabled PyTorch, Transformers 5.17.0, GGUF 0.19.0 and the wrapper’s [Python dependencies](custom_nodes/ComfyUI-MAGI2Wrapper/requirements.txt). Keep the Mac build of PyTorch. The installer uses only the Python standard library. It leaves Python dependencies, core code, launch flags, model paths and weights alone.

1. For the full Apple Silicon source tree, run the commands from `integrations/magi2`. If you have a separate archive, use the directory containing `install_magi2.py`.
2. Keep the [60 model files](model-files.csv) under the configured `magi2` folder and, for **25**, `rife_v4.26.safetensors` under `frame_interpolation`. The 247.2 GiB MAGI-2 files and RIFE weights are external. If the weights live outside the standard folders, register them in Desktop or `extra_model_paths.yaml`. The optional size check does not configure paths.
3. With the destination ComfyUI stopped, replace the example paths and run the checks. The first two commands below the variables are read-only. Add `--install` only when the proposed changes are correct.

```sh
CORE="/path/to/ComfyUI"
MODELS="/path/to/models"
python3 -B verify_package.py
python3 -B install_magi2.py "$CORE" --models-dir "$MODELS"
python3 -B install_magi2.py "$CORE" --models-dir "$MODELS" --install
```

4. Save the rollback path printed by the installer. Start ComfyUI and refresh the browser. The seven folders in [custom_nodes](custom_nodes/) load as siblings. The installer copies only the selected Metal graphs. With `--models-dir` it checks MAGI-2 files and adds a RIFE check for **25**. The upstream wrapper examples and tests stay in the distribution as test fixtures. To copy the [optional reference MP4](sample/MAGI2-Breakwater-50-12.5fps.mp4), add `--copy-sample` and, for shared inputs, `--input-dir "/path/to/shared/input"`. The [API versions](api/) stay in this package. The [two patches](upgrade/) are already applied to the supplied source.

The installer verifies [file hashes](SHA256SUMS.txt) and leaves identical files in place. It backs up and upgrades only recognized earlier copies of the wrapper’s `backend/stream.py`, `backend/sampler.py`, `nodes.py` and four documentation files. Other file conflicts stop installation. Save customized graphs under new names before applying an update. With the server stopped, use the same package and input path for rollback.

```sh
python3 -B install_magi2.py "$CORE" --rollback "/path/to/rollback-magi2-plus-..."
```

## Source and terms

Read the [MAGI agreement](LICENSE), [notice](NOTICE), [third-party license list](THIRD_PARTY_LICENSES.md) and [wrapper change record](MODIFIED.md) before use or redistribution. The wrapper and model have separate usage terms. The [dense implementation](custom_nodes/MAGI2MacDense/README.md) includes source credits. Use the [portable report](BENCHMARKS.md) for this release.

The Metal components retain the [Apple Silicon pack license](custom_nodes/MAGI2MacDense/licenses/LICENSE), [pack credits](credits/AppleSilicon-notices.txt), [Cider notice](custom_nodes/MAGI2MacDense/licenses/cider-MIT.txt), [CCV notice](custom_nodes/MAGI2MacDense/licenses/ccv-BSD-3-Clause.txt), [Comfy Kitchen notice](custom_nodes/MAGI2MacDense/licenses/Comfy-Kitchen-Apache-2.0.txt) and [PyTorch license](custom_nodes/MAGI2MacBF16/PyTorch-LICENSE.txt).
