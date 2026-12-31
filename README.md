# ComfyUI-AppleSilicon-Optimized

Run FP8 and INT8 models on Mac and speed up image, video, audio and 3D
workflows with Metal kernels for Apple Silicon. Standard workflows pick up
compatible optimizations automatically. The most recent tests used an
**M5 Ultra**. M5 Max has earlier coverage. M1–M4 support is experimental.

**Latest core check on ComfyUI v0.50.0** · [`507b5830`](https://github.com/Comfy-Org/ComfyUI/commit/507b58302b1a4c466d64be50aca5173c88c30da6) · 25 commits after the tag · **31 December 2026**

PyTorch 2.15.0 · torchvision 0.29.2 · Comfy Kitchen 0.2.45 · frontend 1.62.4 · Manager 4.8

[Install or update](#installation) · [Five starter workflows](workflows/README.md) ·
[Compatibility](#supported-configurations) · [Timings](#latest-results--m5-ultra-80-gpu-cores) ·
[Settings](#environment-variables) · [Release notes](CHANGELOG.md)

## What changed since December 20

- **MiniMax H3** gains [Spark Metal](docs/h3-acceleration.md#spark-metal-for-standard-h3-video)
  at 10%, 12.5% and 20%,
  Forecast Cache and downstream LoRA controls in **H3 Acceleration · Simple**.
  The [exact query cache](benchmarks/m5-ultra-h3-131k.md) now supports up to
  131,072 packed tokens. [pi-H3 1.5](docs/pi-h3.md) pairs each two- or four-step
  adapter with its schedule and includes a DWD decoder. Try the
  [short four-step example](workflows/pi_h3_4step_spark.json).
- **MAGI-2** runs as an [optional M5 Ultra companion](integrations/magi2/README.md)
  with streamed INT4 ConvRot weights, optimized BF16, dense and spatial INT8,
  Spark, RIFE and two [eight-step UniPC2 modes](integrations/magi2/UNIPC.md).
  A 10-second Breakwater clip took **9m 53s** with 16-step Euler and **5m 05s**
  with eight-step LogSNR. Both used Spark 12.5%. The shots differ.
- **INT8 Metal Dense Attention** is a new, off-by-default setting under
  **Settings → Apple Silicon → Attention**. It applies to eligible M5 calls
  in newly queued jobs. Use [per-model controls](docs/int8-attention.md) to
  override it. The [2048 × 2048 tests](benchmarks/m5-ultra-dense-default.md)
  cover Krea 2, MOSS and Ideogram 4. Wan and Tatami also have Simple nodes.
- **ComfyUI 0.50 examples** show our ImageSR precision selector, Tatami
  adapters, H3 Character Swap, Forecast Cache and Wan ID-V2V controls. The [offline installer](integrations/m5_comfy050/README.md)
  includes generated demo inputs and checks the selected models.
- **Compatibility fixes** restore the MOSS, FLUX.3 and YuE2 fast paths, keep opaque
  alpha intact during Lanczos resizing, bound large MPS attention tiles and
  fix SDForcer geometry on Mac. Text generation adds packed W3 products and
  wider DFlash verification. Three H3 comparison graphs now preserve their
  sampler, step count and video bit depth on import. MOSS at 1248 × 832 went from
  [31.27 s to 17.63 s warm](benchmarks/m5-ultra-comfy0500-dec29.md#follow-up-timings)
  after the fast path was restored.

**MAGI-2 terms** · The separate companion includes materials subject to the
[MAGI Model Community License](integrations/magi2/LICENSE), including its
acceptable-use policy and restrictions on commercial use, training and
redistribution. Review its [notice](integrations/magi2/NOTICE) and
[modifications](integrations/magi2/MODIFIED.md). The Apple Silicon node pack
uses [GPL-3.0](LICENSE). Model weights are separate and have their own terms.

## Choose a workflow

The main template picker now offers **five** starters. The [workflow guide](workflows/README.md)
lists required models, optional components and the full comparison library.

| Task | Start with |
|---|---|
| Generate video with audio | [H3 Spark](workflows/h3_spark.json) or [pi-H3 in four steps](workflows/pi_h3_4step_spark.json) |
| Write prompts | [Prompt Studio](workflows/apple_silicon_prompt_studio.json) with a [configured endpoint](docs/prompt-studio.md) |
| Upscale 2× | [Image](workflows/apple_silicon_vsr_neural_image.json) or [video](workflows/apple_silicon_vsr_neural_video.json) with the [optional VSR runtime](docs/super-resolution.md) |

Each example uses a custom node. The two optional installers start with **four of seven** [ComfyUI 0.50 examples](integrations/m5_comfy050/README.md)
and **four of 28** [MAGI-2 examples](integrations/magi2/README.md). Use `--only`
with workflow numbers or `--all-workflows` for the whole set. Existing user
workflows stay in place. Scripts that read the main pack's API exports should
use [`workflows/api/`](workflows/api/) now.

For a fixed-seed comparison, start with the global INT8 switch off and check
the graph's own settings. Both H3 starters explicitly select Spark. **Exact**
means byte-identical to the stated reference on the tested path. INT8 attention,
Spark, temporal reuse and different samplers can change the video, image or audio.
See the [numerics policy](#numerics-policy).

## Installation

**Updating an existing clone** · Stop ComfyUI and update this node pack through
Manager or run `git pull --ff-only` inside `custom_nodes/ComfyUI-AppleSilicon-Optimized`.
Restart ComfyUI and refresh the browser. The installer leaves ComfyUI core at
its current revision. MAGI-2 has a [separate install and upgrade step](integrations/magi2/README.md#install-on-another-copy-of-comfyui).

**New installation** · Use [Manager](#comfyui-manager) or [clone the repository](#clone--comfyui-desktop).
Setup runs in that instance's Python before Torch loads. You need an Apple
Silicon Mac, a virtual environment and a supported Python 3.10–3.14 build.
The full native paths need a Metal 4.1 compiler and toolchain. Testing used
macOS 27.0.1. The torchvision wheels exclude Python 3.14.1.

**Check your PyTorch version first.** Setup can replace an unreviewed build,
including a newer one. It selects PyTorch 2.15.0 and torchvision 0.29.2 on
Python 3.11+ or 2.14.1 and 0.29.1 on Python 3.10. Reviewed 2.14.0/0.29.0,
2.14.1/0.29.1 and 2.15.0/0.29.2 pairs are kept when source, import and header
checks pass. Torchaudio is preserved. To keep an existing build, see the
[opt-out instructions](#check-opt-out-and-troubleshoot) before launching.

To move an existing virtual environment to 2.15, stop ComfyUI and run
`./.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2`
from the ComfyUI directory. Then run the check below. PyTorch changes can
affect fixed-seed outputs. [Comparison with 2.14.1](benchmarks/m5-ultra-torch215-nov09.md).

### ComfyUI-Manager

1. If your Manager permits **Install via Git URL**, install
   `https://github.com/luix93/ComfyUI-AppleSilicon-Optimized`.
2. Manager installs the dependencies and invokes this pack's `install.py`.
3. Restart ComfyUI. First-launch setup or queued package changes run at
   prestartup, before Torch loads. Wait for
   **Setup verified** or **Already configured** in the console.

Unchanged subsequent launches use a local completion record: no downloads,
package installation or Torch probe. A changed tested profile, pack requirements
or relevant installed runtime triggers setup again. If another extension has
already imported Torch before setup runs, stop ComfyUI and use the manual
installer below; the running process is left unchanged.

### Clone / ComfyUI Desktop

Stop ComfyUI. In Terminal, replace the first path with your actual ComfyUI folder:

```bash
cd "/path/to/ComfyUI"
git clone https://github.com/luix93/ComfyUI-AppleSilicon-Optimized custom_nodes/ComfyUI-AppleSilicon-Optimized
```

For Desktop, clone into the selected instance's actual `custom_nodes` folder,
not the application bundle. Launch that instance; the hook uses the Python
Desktop launched, so no virtual-environment activation is needed. Pip-less
environments use a disposable pip helper targeting that exact Python.

Start ComfyUI normally. Native acceleration is automatic on macOS/MPS.
**M5-or-newer chips (any tier) with stable PyTorch 2.14.x or 2.15.0 use native PyTorch
attention by default**, avoiding the older attention router on eligible calls.
Hardware gating follows what each route needs: portable Metal fusions (for
example MOSS, Fibo 2, Flux.3, Qwen-Image 2.1, LTX 2.5 and SeedVR2 elementwise,
RoPE and CFG routes) run on any Apple Silicon; TensorOps/MPP matmul2d kernels
(INT8 GEMM, flash41, query-cache and tile32 attention, H3 Dense/SOL) need M5 or
newer, because M1–M4 compile them but compute wrong results; Ultra-measured
tile schedules apply only to Ultra parts. Explicit backend settings remain authoritative. First launch/use can take longer while native extensions compile.
If Apple developer tools are missing, `xcode-select --install` opens their
installer; ensure the selected tools include the required Metal compiler.
Unavailable extension paths retain their existing fallbacks.

### Check, opt out and troubleshoot

From your ComfyUI directory:

```bash
# Optional: finish setup manually while ComfyUI is stopped.
./.venv/bin/python custom_nodes/ComfyUI-AppleSilicon-Optimized/install.py

# Read-only: show the interpreter, package versions and reviewed-build status.
./.venv/bin/python custom_nodes/ComfyUI-AppleSilicon-Optimized/install.py --check

# Install this pack's dependencies while retaining your Torch/vision versions.
./.venv/bin/python custom_nodes/ComfyUI-AppleSilicon-Optimized/install.py --keep-torch
```

For Manager installs, `ASFP8_SETUP_KEEP_TORCH=1` supplies the same opt-out.
Set it before first launch to retain Desktop's existing Torch/vision. An explicit
`--keep-torch` choice is recorded and retained across automatic setup checks;
run the installer without that flag/environment variable to select the tested
profile again. If your environment is named `venv` or lives elsewhere, replace
`.venv/bin/python` with that environment's Python. The installer rejects a
global/system interpreter and leaves non-Apple-Silicon environments unchanged.
`ASFP8_NATIVE=0` disables automatic native feature activation at startup;
individual feature overrides still take priority. Approximate H3 modes remain off
unless selected explicitly. See [all settings](#environment-variables).

**Earlier M5 Max attention regression** · earlier package versions incorrectly required
Ultra-specific custom-kernel validation before selecting native PyTorch 2.14.
Installing the pack could therefore select older attention paths instead. The
startup selection is now independent; this fix has routing-unit-test coverage,
but the tester's reported 140 → 200 s/step slowdown has not been reproduced or
re-benchmarked. After updating, restart and look for
`native PyTorch attention defaults` and `PyTorch 2.14.1 SDPA selected` (or `2.15.0`) in the log.
Existing explicit backend overrides must be checked separately.

Setup downloads and resolves wheels before changing packages, verifies the
reviewed Torch/vision checksums and Torch source revision, and then installs
from that local wheel set. Before/after package-version records are saved under
`_runtime/setup/`; they are diagnostic records, not full environment backups.
PyTorch is shared with other custom nodes, so dependency conflicts are reported
by `pip check` after setup. No models or private media are read by setup.

The pack's startup prerequisite helper can install a missing `ninja` and restore
stripped Torch headers from a matching local cache. `ASFP8_AUTOFIX=0` disables
that helper. Neither optional Super Resolution weights/runtime nor LLM models
are downloaded by the main installer; their separate setup is documented in
[Super Resolution](docs/super-resolution.md) and [Prompt Studio](docs/prompt-studio.md).

## Supported configurations

| ComfyUI build | What we verified on M5 Ultra |
|---|---|
| **0.50.0 + 25** · [`507b5830`](https://github.com/Comfy-Org/ComfyUI/commit/507b58302b1a4c466d64be50aca5173c88c30da6) · Dec 31 | [Compatibility check](benchmarks/m5-ultra-comfy050-dec31.md) with Manager 4.7 and 4.8. All 16 pack and 12 MAGI-2 node definitions matched. The release check opened and exported all 60 retained visual graphs, including the 13 starters, in a clean instance. |
| **0.50.0 + 18** · [`cf82f2ac`](https://github.com/Comfy-Org/ComfyUI/commit/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733) · Dec 29 | [Latest timed 35-case regression](benchmarks/m5-ultra-comfy0500-dec29.md) with Manager 4.7. All cases repeated their warm hashes. Median time was 2.1% longer than v0.49.1. |
| [v0.49.1](benchmarks/m5-ultra-comfy0491-dec16.md) · [v0.48.2](benchmarks/m5-ultra-comfy0482-dec14.md) · [v0.47.1](benchmarks/m5-ultra-comfy0471-dec02.md) | Earlier regressions with PyTorch 2.15.0. New examples that use ComfyUI 0.50 nodes need the updated core. |

**Reproducing older seeds** · Seven of the 35 cases changed after ComfyUI
updated Lanczos resizing. Start with `ASFP8_LANCZOS=pillow` to reproduce
the earlier resize. The default keeps the new colors and fixes opaque alpha
in LA and RGBA images. [Resize behavior](docs/numerics.md#lanczos-resizing)

| Hardware or runtime | Scope |
|---|---|
| M5 Ultra, 80 GPU cores, 256 GiB, macOS 27.0.1 | Current test machine. PyTorch 2.15.0, torchvision 0.29.2, Kitchen 0.2.45 and frontend 1.62.4. |
| M5 Max | Earlier tests. The December 31 checks ran on Ultra only. |
| Other M5 and newer chips | Eligible kernels depend on the GPU and compiler. Ultra-specific tuning stays on Ultra. |
| M1–M4 and older macOS | Experimental. Portable Metal routes can run. TensorOps paths stay off. |
| PyTorch 2.14.1 / 0.29.1 or 2.14.0 / 0.29.0 | Reviewed pairs retained by setup. See the [earlier regression](benchmarks/m5-ultra-comfy0442-nov08.md) and [PyTorch comparison](benchmarks/m5-ultra-torch215-nov09.md). |
| Intel Mac, Windows or Linux | Apple acceleration is unavailable. Automatic setup leaves these environments unchanged. |

Check the startup log for disabled routes. A kernel can require a particular
source revision, device, model shape or compiler even when the workflow loads.
The [benchmark index](benchmarks/README.md) records older builds and measurement scope.

## Latest results — M5 Ultra (80 GPU cores)

**[New local models on ComfyUI 0.50](benchmarks/m5-ultra-comfy050-models-dec29.md)** ·
[Workflows and offline installer](integrations/m5_comfy050/README.md) ·
[Checkpoint list](integrations/m5_comfy050/models.md)

On an 81-frame shot, Wan ID-V2V took 385.75 seconds in vanilla ComfyUI,
115.29 seconds with the pack and **74.42 seconds with Dense Metal**.
Tatami produced five maps in 15.36 seconds with runtime adapters, versus
52.58 seconds with stock merging. These modes can change pixels.
The ImageSR stock-math option reproduced both single and tiled references.
SDForcer ran through textured GLB export in 123.97 seconds on MPS with
the new CPU geometry path.

### Dense INT8 for high-resolution images

In [2048 × 2048 sampling tests](benchmarks/m5-ultra-dense-default.md), switching
**INT8 Metal Dense Attention** on reduced MOSS from 132.17 to 105.73 s,
Ideogram 4 from 103.90 to 92.13 s and Krea 2 from 31.90 to 28.09 s.
Both sides used this pack. The setting changed fine details in all three images.
For a single model, use [Attention Backend](docs/int8-attention.md) with
`dense_metal_auto` or `standard_apple`.

### Spark Metal for MiniMax H3 · December 29, 2026

The [pi-H3 comparison](docs/pi-h3.md#measured-performance) took **7m 17s** for
a four-step 768p clip of about ten seconds with full attention and **5m 12s**
with Spark 12.5%. The two-step preset protects both steps, so every call
stays dense.

**Experimental, off by default.** Try [the study workflow](workflows/h3_spark.json)
or choose **Spark Metal · 12.5% experimental** in **H3 Acceleration · Simple**.
Set cache and token reduction to **Off**. The M5 implementation targets
standard text-to-video with audio. It can change both picture and sound.

[Setup and limits](docs/h3-acceleration.md#spark-metal-for-standard-h3-video) ·
[Timings and quality comparisons](benchmarks/m5-ultra-h3-spark-dec29.md) ·
[API workflow](workflows/api/h3_spark.api.json)

### MAGI-2 · December 31, 2026

**Breakwater, 896 × 512, 10 seconds, 12.5 fps, seed 370** · The same INT4
ConvRot checkpoint and Spark 12.5% ran on an M5 Ultra with 256 GiB.
Each time covers one prompt through a native MP4 with stereo audio. Server
startup and interpolation are excluded.

| Workflow | Sampler | Prompt to MP4 | Peak process footprint |
|---|---|---:|---:|
| 28 | Euler, 16 steps | 9m 53.1s | 181.0 GiB |
| 30 | UniPC2 LogSNR, 8 steps | **5m 04.5s** | 183.2 GiB |
| 31 | UniPC2 Shifted, 8 steps | **4m 59.0s** | 181.7 GiB |

Both eight-step runs took about half the time. LogSNR stayed closer to Euler
on this shot by average frame similarity. The timing gap between the two
eight-step runs is too small to rank the solvers from one run each. Changing
the sampler can change motion and sound. [Timings and frame comparisons](integrations/magi2/UNIPC.md)

The [separate installer](integrations/magi2/README.md#install-on-another-copy-of-comfyui)
ships code, examples and a model inventory. The 247.2 GiB of MAGI-2 model
files and the RIFE weights are external. The measured cache settings target a
256 GiB Mac. A smaller cache can increase SSD reads. Lower-memory Macs have
no verified minimum here.

**Canyon, 65 frames, 16 steps** · The Mac wrapper supplies the vanilla reference with optional MAGI-2
accelerators off. These timings cover one fresh prompt through native MP4
export at 12.5 fps, seed 42, 16 steps, PyTorch 2.15.0 and ComfyUI `cf82f2ac`.
The exact run matched every recorded sampler state and both media streams.
INT8 can change both picture and sound.

| Workflow · 65 frames | Before (vanilla Mac) | After (optimized) | Speedup |
|---|---:|---:|---:|
| 896 × 512 · BF16, full attention | 728.94 s | **567.08 s** | **1.29×** |
| 896 × 512 · INT8, 50% spatial | 728.94 s | **363.61 s** | **2.00×** |
| 896 × 512 · INT8, 12.5% spatial | 728.94 s | **330.88 s** | **2.20×** |
| 640 × 352 · INT8, dense | 354.47 s | **235.42 s** | **1.51×** |

[All timings, controls and cache settings](benchmarks/m5-ultra-magi2-dec29.md) ·
[Spark at 896 × 512](integrations/magi2/SPARK.md) ·
[Install and pick a workflow](integrations/magi2/README.md) ·
[Timing CSV](integrations/magi2/results/comparisons.csv)

### Other models

The historical stock/optimized pairs below use [core `1d2ea294`](https://github.com/Comfy-Org/ComfyUI/commit/1d2ea2948d33dfda4d7cfe58c6d234968aa62cf8),
with FLUX.3 on v0.41.2 and MOSS on `7a283320`. See the
[December 29 regression](benchmarks/m5-ultra-comfy0500-dec29.md) for newer warm measurements.

**Table updated 2026-11-01 · 256 GB unified memory · macOS 27.0 · PyTorch 2.14.1** (PyTorch 2.15.0 matches these timings; YuE2 is about 7% faster)

**Changes behind this table.** The Fibo and MOSS rows in the table below are measured with these changes; the other figures are incremental comparisons:

- **Pixal3D / Trellis 2 image-to-3D (nightly `fca60fe7`+, new):** the
  multi-view workflow crashed on MPS in stock ComfyUI and now completes in
  **118.5 s**. Single-view Pixal3D runs in **172.7 → 72.1 s (2.40×)** and
  Trellis 2 in **299.3 → 118.1 s (2.53×)**. The fixes: a 2³²-element stride in
  `grid_sample`, PyTorch's MPS `bincount` (27 s per call on 6.3 M voxels), and
  the bake nodes' ray casting, UV rasterizer and voxel search, now exact Metal
  kernels. Every deterministic node matches stock byte for byte.
  [Report](benchmarks/m5-ultra-pixal3d-nov13.md)
- **RelayVSR video upscaling (nightly `fca60fe7`+, new):** a 294-frame
  864×480 clip runs ×2 in **48.3 → 25.4 s (1.90×)** and ×4 in
  **227.3 → 91.2 s (2.49×)**, byte-identical to stock ComfyUI. Kitchen's
  window attention runs as cached, batched tiles through PyTorch's MPP kernel
  with a bit-packed mask and fully masked blocks skipped. The keyframe DiT keeps
  ComfyUI's INT8 W8A16 path, which is faster here than the pack's W8A8.
  [Report](benchmarks/m5-ultra-relayvsr-nov09.md)

- **ComfyUI v0.44.2 (stable):** every case matches the v0.43.2 bytes. The H3
  VAE fast path now follows upstream's split attention API. Without that repair
  it would step aside on v0.44 (decode 11.85 s instead of 10.43 s). MOSS admits
  the new `ops.py`. The new Sol-H3-VAE decoder runs upstream's code.
  [Regression report](benchmarks/m5-ultra-comfy0442-nov08.md)
- **ComfyUI v0.43.2 (stable):** the Fibo 2.0, MOSS, Flux.3 and YuE2 fast routes
  are reviewed and admitted on the new core and Kitchen 0.2.40. Without the repairs,
  those routes would step aside: MOSS 34.2 s instead of 18.9 s, Fibo Dev 38.2 s
  instead of 31.7 s. MOSS edit references and attention bias run upstream's path.
  [Regression report](benchmarks/m5-ultra-comfy0432-nov01.md)

- **Fibo 2.0 (new):** Dev and Edit Turbo get an exact route: joined CFG rows,
  fused norm/modulation/residual passes and tile32 attention. Dev 1024², 30
  steps: **88.49 s stock → 31.87 s (2.78×)**, of which 38.47 → 31.87 s comes
  from this route. It is byte-identical to the previous pack.
  [Report](benchmarks/m5-ultra-fibo2.md) · [Controls](docs/fibo2.md)
- **MOSS-Image, exact:** the exact route now joins the two CFG branches through
  its INT8 projections and uses a MOSS INT8 tile schedule and 32-row attention
  tiles. It also gains contributed RMS/modulation and Q/K-RoPE fusions. SFT at
  25 steps, warm with the prompt already encoded, now takes **20.43 → 17.48 s**
  at 1024² and **32.39 → 28.43 s** at 1248², byte-identical to the previous
  route.
  [Report and stock pairs](benchmarks/m5-ultra-moss-exact-combo.md#readme-table-pairs-october-23)
- **Opt-in INT8 attention (M5):** a new `dense_metal` backend (Dense Metal) with
  Kitchen-style numerics, available for H3 and other long-sequence models. The
  MiniMax H3 864×480 15-second clip takes **799.65 → 588.57 s (1.36×)** with
  every call quantized, or **662.04 s** with steps and layers protected. It
  changes outputs and is off by default.
  [Report](benchmarks/m5-ultra-int8-attention.md) · [Controls](docs/int8-attention.md)
- **Krea2 INT8:** an exact paired gate/up FFN, about 1% faster.

### Complete performance table

**Stock and optimized columns are matched measurements from the linked benchmark
reports.** Earlier optimized implementations are never used as stock baselines. The last column records the November 1 warm run.
See the [December 29 speed check](benchmarks/m5-ultra-comfy0500-dec29.md) for
current timings. Speedups below use each report's paired measurements.

- Established model pairs: `v0.39.0-33-g1d2ea294`, including later kernel follow-ups.
- Flux.3 and preprocessing pairs: **v0.41.2 / Kitchen 0.2.37**.
- MOSS and Fibo 2.0 pairs: measured 2026-10-23 on **core `7a283320` (`v0.42.0-19`) / Kitchen 0.2.39**.
- The last column uses **ComfyUI v0.43.2 / Kitchen 0.2.40**, 2026-11-01. ComfyUI v0.44.2 (2026-11-08) reproduces these bytes, with timings in line. All use **PyTorch 2.14.1**. On PyTorch 2.15.0 (2026-11-09), timings are equal and each route is exact against 2.15's own path; output bytes differ from 2.14.1 where 2.15 changed native ops. Nightly `fca60fe7` (2026-11-09) reproduces the 2.15 bytes and timings. v0.47.1 (2026-12-02, Kitchen 0.2.42) changes no output; since the November 9 stock-parity fix, Flux.2 and LTX run about 3–5% slower than this column and equal stock's bytes.

<!-- Canonical current benchmark table: update the date, measurements and linked report together after validated runs. -->

| Workflow | Before (stock) | After (optimized) | Speedup | Nov 1 core check |
|---|---:|---:|---:|---:|
| SDXL, 896×1152 / 12 steps | 2.61 s | **2.40 s** | **1.09×** | 2.53 s |
| Z-Image Turbo, 1024×1024 / 8 steps | 7.86 s | **3.44 s** | **2.28×** | 3.53 s |
| Flux.2 Klein 9B, text-to-image / 1024×1024 / 4 steps | 5.61 s | **2.27 s** | **2.47×** | 2.37 s⁵ |
| Flux.2 Klein 9B, image edit / 1024×1024 / 4 steps | 9.25 s | **4.64 s** | **1.99×** | 4.64 s⁵ |
| Ideogram 4, 1024×1024 / 12 steps / dual-model CFG | 43.54 s | **17.78 s** | **2.45×** | 17.16 s⁵ |
| Krea2 Turbo, 1448×1448 / 8 steps + LoKr | 27.45 s | **13.63 s** | **2.01×** | 13.39 s |
| Krea2 Turbo, same workflow without LoKr | 27.54 s | **13.96 s** | **1.97×** | 13.53 s |
| Krea2 Turbo, 1024×1024 / 8 steps / no LoKr | 15.63 s | **6.13 s** | **2.55×** | 5.98 s |
| Qwen-Image 2.1, 1024×1024 / 25 steps | 28.94 s | **12.66 s** | **2.29×** | 12.48 s |
| Qwen-Image 2.1 edit, generated reference / 1024×1024 / 40 steps | 50.47 s | **23.00 s** | **2.19×** | 22.80 s |
| MiniMax H3, 864×480 / 124 frames / 20 steps | 236.97 s | **141.65 s** | **1.67×** | 144.88 s |
| LTX 2.5, diffusion VAE / 1280×704 / 121 frames / 8+3 steps | 90.82 s | **46.16 s** | **1.97×** | 44.81 s |
| LTX 2.5, convolutional VAE / same clip and original tiling | 50.98 s | **32.05 s** | **1.59×** | 30.92 s |
| Wan 2.2 I2V 14B×2, 512×512 / 81 frames / 20 steps / CFG 3.5 | 421.16 s | **304.33 s** | **1.38×** | ≈284.92 s² |
| Wan 2.2 I2V 14B×2, same clip / 4-step LoRAs / CFG 1 | 46.14 s | **31.90 s** | **1.45×** | 30.45 s² |
| SeedVR2 7B INT8, 2400×1600 → 7200×4800 / 1 step | 66.29 s | **45.15 s** | **1.47×** | 44.76 s³ |
| YuE2 3B INT8, controlled 8 s / 128 ABC tokens / 32 steps | 124.19 s | **5.78 s** | **21.49×** | 5.86 s |
| Flux.3 distilled, T2I / 1024×1024 / 16 steps | 12.12 s | **6.17 s** | **1.96×** | 5.80 s⁵ |
| Flux.3 Base, T2I / 1024×1024 / 50 steps / CFG 3.5 | 69.15 s | **35.47 s** | **1.95×** | 33.38 s⁵ |
| Flux.3 distilled, edit / 1376×752 / 16 steps | 21.94 s | **13.35 s** | **1.64×** | 12.80 s⁵ |
| Flux.3 Base, edit / 896×1152 / 50 steps / CFG 3.5 | 118.77 s | **75.35 s** | **1.58×** | 70.82 s⁵ |
| MOSS-Image SFT, 1024×1024 / 25 steps / CFG 2.5 | 69.34 s | **19.09 s** | **3.63×** | 18.92 s⁵ |
| MOSS-Image Base, 1024×1024 / 25 steps / CFG 2.5 | 70.38 s | **19.76 s** | **3.56×** | 19.53 s⁵ |
| MOSS-Image SFT, 1248×1248 / 25 steps / CFG 2.5 | 88.41 s | **30.25 s** | **2.92×** | 29.83 s⁵ |
| MOSS-Image SFT, 1248×1248 / 50 steps / CFG 2.5 | 155.49 s | **58.67 s** | **2.65×** | —⁴ |
| Fibo 2.0 Dev INT8, 1024×1024 / 30 steps / CFG 5 | 88.49 s | **31.87 s** | **2.78×** | 31.65 s⁵ |
| Fibo 2.0 Edit Turbo INT8, 1024×1024 reference / 4 steps | 16.19 s | **6.61 s** | **2.45×** | 6.32 s⁵ |
| SeedVR2 7B INT8 video, 416×736 → 832×1472 / 120 frames | Not measured | **124.66 s** | — | 123.02 s³ |
| SeedVR2 7B INT8 video, 25-frame processing screen / same dimensions | 34.18 s | **27.81 s** | **1.23×** | — |
| Pixal3D single view → textured GLB (4096² bake) | 172.73 s | **72.09 s** | **2.40×** | 72.09 s⁷ |
| Trellis 2 single view → textured GLB (4096² bake) | 299.32 s | **118.08 s** | **2.53×** | 118.08 s⁷ |
| Pixal3D multi-view (4 views) → textured GLB | crashes | **118.54 s** | — | 118.54 s⁷ |
| RelayVSR ×2 INT8, 864×480 → 1728×960 / 294 frames | 48.31 s | **25.40 s** | **1.90×** | 25.40 s⁶ |
| RelayVSR ×4 INT8, 864×480 → 3456×1920 / 294 frames | 227.27 s | **91.22 s** | **2.49×** | 91.22 s⁶ |
| YuE2, saved full-song workflow / 83.2 s song | Not measured | **34.12 s** | — | 34.43 s |
| YuE2 Mothersuperior, 20 s | Not measured | **21.94 s** | — | 22.23 s |
| BiRefNet, 4 synthetic frames | 21.786 s (CPU) | 0.757 s (MPS) | 28.78× | 0.770 s |
| Multi-person SDPose + detector, 4 frames / 8 crops | 2.943 s | 1.448 s | 2.03× | 1.467 s |
| DA3 Mono Large, 8 frames | 0.456 s | 0.416 s | 1.10× | 0.409 s |
| DA3 Base multi-view, 8 frames | — | — | — | 0.118 s |

Speedup = stock time ÷ optimized time. **2×** means twice the processing speed;
**1.2×** means 20% faster. **—** means no measurement is published for that cell.

¹ On October 19 the full-song YuE2 initial sweep was slower; an isolated two-run
confirmation returned to the preceding timing range. The October 23 (35.24 s) and
November 1 (34.43 s) regressions matched that confirmation.

² Wan retains current upstream quantized-linear semantics; output bytes differ
from v0.41.2. The timing comparison crosses that core change. The November 1 regression
ran only the four-step workflow (30.80 → 30.45 s, byte-identical). The 20-step
value applies the same −1.1% to its October 23 value and was not re-measured.

³ SeedVR uses new synthetic media at the same dimensions. Its November timings
validate execution and bounded memory, rather than input-matched regression.
The SeedVR 25-frame screen was not rerun.

⁴ MOSS SFT 1248² / 50 steps was not part of the November 1 regression. Stock MOSS
1248² values are one run each; the other stock/optimized pairs are two-run means.

⁵ From ComfyUI v0.43 the Flux.2 VAE runs in FP16 on MPS (upstream `d07dff45`;
BF16 before). Decoded images and encoded references therefore differ slightly from
earlier cores and from the stock/optimized pair columns. Sampling is unchanged, and
MOSS frames are about 55 dB from October 23.

⁶ RelayVSR needs ComfyUI nightly `fca60fe7`+ and Kitchen 0.2.41; measured
2026-11-09 on PyTorch 2.15.0. Stock runs with `--use-pytorch-cross-attention`,
the backend the pack selects; its default sub-quadratic attention takes
48.5 s / 227.0 s with different bytes. Latent and frames match stock byte for
byte. [Report](benchmarks/m5-ultra-relayvsr-nov09.md)

⁷ Image-to-3D needs ComfyUI nightly `fca60fe7`+; single runs on 2026-11-13,
PyTorch 2.15.0, stock with `--use-pytorch-cross-attention`. Stock's multi-view
run fails on MPS; with only that crash fixed it takes 267.5 s. Outputs match
stock byte for byte through the VAE decodes; the remesh after them is
non-deterministic in stock. [Report](benchmarks/m5-ultra-pixal3d-nov13.md)

The full-song YuE2, Mothersuperior and 120-frame SeedVR2 rows retain their
optimized timings, but have **no measured full-workflow stock comparison**.
YuE2's original 83.2-second song took **354.18 s** on the earlier GPU stack;
that already used our MPS placement patch, so it is not stock. Later 50.46 s /
31.35 s YuE2 controls and the 128.18 s SeedVR2 control already included further
optimizations and must not be used to calculate stock speedup.
[Original YuE2 measurements](benchmarks/m5-ultra-yue2.md) ·
[Later YuE2 GPU comparisons](benchmarks/m5-ultra-torch2141-retest.md#yue-full-song-and-adapter-gpu-checks) ·
[SeedVR2 incremental comparison](benchmarks/m5-ultra-seedvr2-vae2141.md#video-fusion-and-scheduling-screens).

The SeedVR2 25-frame row is a genuine stock-arithmetic comparison with memory
safety guards retained. It includes processing and first-frame PNG, but excludes
video export; it is not a measured five-second stock run.
[25-frame stock comparison](benchmarks/m5-ultra-seedvr2-video-memory.md#scheduling-experiments).

Generation timings include sampling, decode and export; model loading and unchanged
conditioning are cached. YuE regenerates tokens/conditioning. MOSS and Fibo also include
fresh text encoding (Fibo Edit also re-encodes its reference), with prompt enhancement off. Flux.3 edit uses identical frozen
expanded prompts, excluding prompt expansion. Preprocessing rows exclude model
loading and video/file IO. Stock baselines omit this pack; Qwen retains its minimal encoder
compatibility shim and SeedVR retains scheduling-only memory protection.
Optional H3 acceleration modes are off in the main table.

The November 1 regression is a single warm observation per case, not a replacement
for repeated benchmark averages. **LTX, Flux.3 and Wan differ from
v0.41.2 after the upstream linear-dispatch change**; these compatibility repairs
preserve updated-core outputs. All final cases repeat their own captured bytes,
and the November 1 pass matches the October 23 bytes in every compared tensor
outside the Flux.2 VAE (⁵). The November 8 pass on v0.44.2 matches November 1 in
every compared tensor.
H3's SOL Metal fast preset (112.42 s) and Dense Metal balanced preset
(129.32 s) were also checked; they are opt-in and not in the main table.
The [November 1 timing report](benchmarks/m5-ultra-comfy0432-nov01.md)
includes previous-version timings, the four guard repairs and numerical scope.
[November 8 regression (v0.44.2)](benchmarks/m5-ultra-comfy0442-nov08.md) ·
[October 23 regression](benchmarks/m5-ultra-comfy042-nightly-oct23.md) ·
[October 19 regression](benchmarks/m5-ultra-comfy0421-smoke.md) ·
[Established baseline](benchmarks/m5-ultra-torch2141-retest.md) ·
[Krea2 follow-up](benchmarks/m5-ultra-krea2-oct2026.md) ·
[Ideogram/H3 follow-up](benchmarks/m5-ultra-ideogram-h3-oct2026.md).

### Model notes and additional measurements

- **MOSS:** the rows include the October 23 exact route, which is byte-identical
  to the preceding pack (see the notes above). The complete pack is not
  stock-byte-identical; a separate MOSS-only configuration passed stock-byte
  comparisons.

  INT8 attention modes, including the Kitchen policy, quantize every call. At
  1.5 MP they saved only 2–4% at 25–28 dB PSNR, so they stay opt-in.
  [Initial benchmarks](benchmarks/m5-ultra-moss-image.md) ·
  [1.5 MP follow-up](benchmarks/m5-ultra-moss-15mp.md) ·
  [Controls](docs/moss-image.md).
- **Flux.3:** distilled uses CFG 1, Base CFG 3.5; both use Euler/simple and INT8
  ConvRot models. Prepared Qwen3.5 weights reduce prompt expansion from 116–117 s
  to about 10 s. With fresh expansion/reference encoding, the original v0.41.2
  edit tests measured 24.01 s distilled / 85.95 s Base.
  [Benchmarks and numerical scope](benchmarks/m5-ultra-flux3.md) · [Controls](docs/flux3.md).
- **Preprocessing:** BiRefNet's large gain includes moving CPU execution to MPS,
  which changes mask rounding. SDPose's feature-only execution preserves tested
  pose outputs. DA3 Base multi-view avoids a Metal camera-head dtype crash;
  experimental batching stays off by default.
  [Measurements and limitations](benchmarks/m5-ultra-vision-preprocessors.md).
- **SAM3.1:** correcting repeated failed Metal compilation reduced two-frame
  warm node time from 4.22 to 0.63 s (6.7×), with identical masks/boxes. This
  compares the previous pack with the corrected pack, not stock ComfyUI, and
  excludes video loading/export. [Report](benchmarks/m5-ultra-sam3.md).

### Prompt enhancers (text generation)

`Generate Text` nodes run the text encoder as a language model, token by token.
ComfyUI converts a quantized encoder to floating weights again for every token.
The pack reads the INT8 or 4-bit weights directly in the matrix product and gets
the same bytes, so there is no conversion and no second copy in memory; Qwen's
layers also run as fused kernels. Tokens are identical to the converted path.

| Encoder (workflow) | Unpatched | Pack | Peak memory, pack |
|---|---:|---:|---:|
| Qwen3-VL 8B INT8 ConvRot (Ideogram 4.6 magic prompt) | 0.7 tok/s | **53–60 tok/s** | 17 GiB (was 31) |
| Qwen3-VL 4B INT8 ConvRot / FP8 scaled | 1.3 / 2.4 | **79 / 74** | 7 / 14 GiB |
| Qwen3 4B BF16 | 6.0 | **79** | 9 GiB |
| Qwen3.5-9B INT8 ConvRot (MOSS Turbo) | 1.0 | **38–44** | 37 GiB, or 22 without a copy |
| Qwen3.5-9B INT8 ConvRot, thinking (H3 Image) | 0.7 | **35–37** | |
| Qwen3.5 2B BF16 | 4.7 | **75–94** | |
| ACE Music Flash INT8 ConvRot, score / music tokens | 1.6 / 1.4 | **126–150 / 160–168** | 12 GiB |
| Gemma 4 E2B INT8 ConvRot (LTX 2.5) | 2.0 | **59–61** | 8 GiB (was 33) |
| Gemma 4 12B INT8 ConvRot | 0.5 | **25** | 18 GiB (was 38) |
| Gemma 3 12B FP8 / FP4 mixed | 1.9 / 0.3 | **21 / 15** | |
| Qwen3.8-27B 4-bit (FastPan2 rewriter) | 0.2 | **14–16** | 91 GiB, or 38 without a copy |

M5 Ultra, 100–200 generated tokens including prefill. Qwen3.5's multi-token
prediction is faster with a converted copy; the pack makes one only if it fits in
free memory and is 6–8% slower without it. Not measured on a smaller Mac. With
MTP `auto` ComfyUI schedules drafts by wall-clock time, so the text for a seed is
not reproducible there (pinned MTP modes and `off` are).
[Measurements, memory and switches](benchmarks/m5-ultra-text-generation.md).

### Qwen3-VL 4B prompt generation in PyTorch

*(Measured on v0.41.2; superseded by the table above, 79 tok/s on v0.48.2.)*
On ComfyUI **v0.41.2**, native PyTorch decoding reaches approximately **70 tok/s**
with the existing Qwen3-VL 4B INT8 ConvRot checkpoint. Latest exact improvements,
compared with our preceding cache/RoPE pass using the same PyTorch SDPA backend:

| Task | Previous exact pass | Updated | Speedup |
|---|---:|---:|---:|
| Text prompt expansion, 117 tokens | 2.22 s | **2.05 s** | **1.08×** |
| Text prompt expansion, 111 tokens | 2.14 s | **1.96 s** | **1.09×** |
| Two synthetic images → video prompt, 60 tokens | 1.37 s | **1.34 s** | **1.02×** |

Warm alternating runs include prefill and cache preparation. Tested outputs match
byte-for-byte; temporary converted weights use **7.49 GiB**. The earlier 42 tok/s
benchmark used basic attention because its standalone harness did not parse CLI
flags; changing attention backend is separate from these exact gains. Historical
10–11× cache results, memory limits, tests and switches are in the
[benchmark report](benchmarks/m5-ultra-qwen3vl-decode.md).

**Large-image safety:** Qwen’s vision encoder can bypass the global attention
router and request a full quadratic score tensor. Oversized basic-attention
calls now use bounded query chunks, preserving image resolution and all keys.
Small calls are unchanged; chunked matrix execution can change floating-point
rounding. This safeguard is separate from the byte-exact decoding optimizations
above. See the [memory-safety validation](benchmarks/qwen-vision-memory-safety.md).

October 13 long-H3 exact follow-up: **412.03 → 399.21 s** for a 10-second,
864×480 / 20-step clip (**3.1% less time**, unchanged latent, frame and audio
bytes). The 15-second two-step screen suggests about 20 seconds saved over
20 steps, not the requested 200 seconds; that projection is not a full-clip
measurement. [Long-clip report](benchmarks/m5-ultra-h3-long-exact.md).

Optional H3 SOL INT8 Hybrid Fast measures **113.79 s at 864×480** and
**371.75 s at 1344×768**, against matched exact-optimized controls of
146.40 / 606.72 s. It changes numerical results and remains opt-in.
Top-k Wide has reported background morphing; the legacy relaxed H3 preset is
currently slower than the exact-optimized default. See the
[current-stack report](benchmarks/m5-ultra-torch2141-retest.md).

For reference/guide-heavy H3 workflows, SOL and dense quantized presets have a
separate **default-off visual reference approximation switch**. SOL also has an
exact protected-prefix optimization.
A matched five-second guide + image-reference test measured **218.98 → 159.07 s
(1.38×)** with SOL Fast and reference approximation; this is an additional
approximation, not a change to the exact default.
[Matched guided tests and quality notes](benchmarks/m5-ultra-h3-reference-attention.md).

The table combines named workflow reports; it is not a promise for other inputs,
hardware or cold model loads. The INT8 routes are not a blanket guarantee of
parity with vanilla ComfyUI. [All benchmark reports](benchmarks/README.md) contain
settings, comparison boundaries, memory measurements and rejected candidates.

## Numerics policy

**Exact means byte-identical to the stated tested reference**, on its validated
stack and inputs. Later exact fusions preserve the selected optimized path;
they do not undo numerical changes already introduced by that path.

| Route | Output behavior |
|---|---|
| Exact kernel/scheduling refinements | Preserve their documented reference bytes, including intermediate rounding where required. |
| Other default native routes | Some use altered quantization or rounding, such as H3 W8A8 SwiGLU and reassociated ConvRot; the entire pack is not bit-exact to stock. |
| Lanczos resize on `cf82f2ac` | The default corrects opaque alpha that would export as 254. `ASFP8_LANCZOS=native` keeps every core value. `pillow` restores the earlier 8-bit resize for the process. |
| H3 cache, sparse/dense INT8 attention and token reduction | Explicit workflow approximations. They can alter detail, composition, motion and temporal stability. |
| Relaxed H3 kernel/VAE flags | Experimental, independently selectable and off by default. |

**Measured against stock (November 9, 2026, PyTorch 2.15.0, M5 Ultra).** On
ComfyUI `fca60fe7`, each family was run with its default routes and again with
its fast modules disabled (`ASFP8_DISABLE=<module>`, which keeps ComfyUI's own
path), and the output bytes were compared. Routes marked † were checked on
v0.44.2 instead, by the PyTorch 2.15 run with their build gates closed.

| Bytes identical to ComfyUI's own path | Changes output bytes (kill switch) |
|---|---|
| Z-Image `lumina_attn_fast`, Flux.2 `flux_attn_fast`, Ideogram 4 `ideogram_fast`, Krea2 `krea2_attn_fast` (with its FFN pair and glue), LTX `ltx_fast`, Wan `wan_fast`, Fibo 2.0 `fibo2_fast`, RelayVSR `relayvsr_fast` (×2 and ×4, latent and frames), Pixal3D / Trellis 2 image-to-3D `trellis2_mps` + `bincount_mps` (through both VAE decodes; the remesh after them is non-deterministic in stock) and the bake kernels `mesh_bake_mps` (per function, against ComfyUI's own), Direct3D-V3 1.0 and 1.1 `direct3d_fast`, ACE Music Flash's language model and audio decoder `ace_music_fast`, Qwen3.5 prompt processing `qwen35_delta_rule`, SDXL GEGLU, Qwen-Image 2.1 T2I, LTX 2.5 RoPE fusion, flux-family `apply_rope`, VAE slice attention, H3 DiT norm/RoPE/glue (with `ASFP8_INT8_OPROJ_FUSE=0`); Flux.3†, MOSS†, SeedVR2 sampling†, YuE2 RoPE†, MPP query-cache attention† | The 3D-convolution decomposition `conv3d_mps` and `wan_vae_fast` in the Wan/LTX VAEs (accumulation order); H3 INT8 o-projection FWHT and W8A8 SwiGLU |

The modules in the right column are accumulation-order or quantization changes.
Over a full workflow they give a different but comparable output: 40 dB PSNR
for the LTX VAE convolution, 25–27 dB for Wan's VAE, whose encoded image
conditions the sampler. Disable a module to get ComfyUI's bytes for that stage.
The [November 9 fix](benchmarks/m5-ultra-comfy-nightly-fca60fe7-nov09.md)
restored parity in the six DiT families listed in the left column. See the
[exactness audit](benchmarks/m5-ultra-comfy-nightly-fca60fe7-nov09.md#exactness-audit-against-stock).

For a quality comparison, keep prompt, seed, model, dimensions, sampler and step
count fixed; inspect the complete output, especially background stability in
video. A small tensor error alone does not establish equivalent quality.
[Detailed numerical contracts and switches](docs/numerics.md).

## Workflow nodes

The [optional MAGI-2 workflows](integrations/magi2/README.md) include native
BF16, accelerated BF16, dense and spatial INT8, [Spark attention](integrations/magi2/SPARK.md), temporal grouping, repeated
prompts, preview reuse and RIFE 2×. They load from **Workflows → 00 MAGI-2**
after installing the companion. All switches apply to their own graph.

Standard model workflows receive startup patches automatically. Additional nodes
are for controls or new functions:

| Node | Purpose |
|---|---|
| Wan Acceleration · Simple | Follow the ComfyUI setting, keep standard Apple attention or request dense INT8 for this model. |
| Tatami Acceleration · Simple | Choose runtime or merged adapters for all five maps. Advanced options override individual maps. |
| H3 Acceleration · Simple | Choose one cache including Forecast, an attention recipe including Spark, optional token reduction and the adapter mode for downstream H3 LoRA stacks. |
| H3 Apple Silicon Acceleration | Advanced settings for the same runtime. MotionCache and Spectrum implementations are bundled. |
| H3 LoRA (Apple Silicon) | Ordered adapter list, including Turbo, with enable/weight/validation per entry. |
| Attention Backend (Apple Silicon) | Select attention on the connected model, including the opt-in approximate `dense_metal` and `dense_metal_v2` for long video sequences. |
| H3 Latent Upscale (Apple Silicon) | MPS-aware latent upscaling with device/precision and memory controls. |
| Apple Silicon Super Resolution | Optional image/video VSR and neural-rendering stages; separate runtime/model installation. |

[H3 setup and quality guidance](docs/h3-acceleration.md) ·
[LoRA/control details and migration](docs/h3-workflow-reference.md) ·
[Latent upscaler](docs/h3-latent-upscaler.md) ·
[Super Resolution](docs/super-resolution.md).

## Prompt Studio

**Apple Silicon Prompt Studio** generates editable prompts for image, video and
audio workflows through **oMLX, LM Studio, Ollama or an OpenAI-compatible server**.
It outputs `prompt` and `negative_prompt` as `STRING` values. The compact node
opens a workspace with creative controls, editable target-model profiles,
image/video-frame/audio references, a searchable prompt library with favorites,
and JSON backup/restore. Classic nodes and Nodes 2.0 are supported.

Start with **Open Studio → Connections**, save your endpoint, discover models,
then select your LLM. The canvas node now has a **model picker**, using the
saved per-connection discovery list, and one **Generate on queue** toggle.
With it off, workflows reuse the editable saved text; with it on, each execution
requests a fresh prompt. The Generate button sends the brief together with
connected image/video/audio inputs automatically, running only the required
upstream nodes. References require a compatible LLM/server. Endpoint setup stays
in Open Studio; you can switch models directly on the node.
API keys stay in a separate private server file, outside workflows and backups.

[Setup and reference support](docs/prompt-studio.md) ·
[Example workflow](workflows/apple_silicon_prompt_studio.json)
## Troubleshooting

- **Setup/download failure:** read the first setup error and run `install.py --check`
  with this instance's Python. Stop ComfyUI before rerunning the installer. Use
  `--keep-torch` if you intend to retain the existing framework. Setup journals
  record package versions; they are not full environment backups.
- **Missing Metal compiler or failed native build:** verify the selected developer
  tools include Metal 4.1. Check the first compiler error; unavailable extensions
  use their existing fallback routes. M1–M4/older-macOS behavior is experimental.
  `unknown type name 'bfloat'` on a conda Python is fixed: update the pack.
- **A regression after an update:** restart after setting `ASFP8_NATIVE=0` to
  disable automatically enabled native groups. Explicit per-feature settings
  still win; compatibility/memory safeguards and connected approximation nodes
  are separate. Disable H3 approximation selectors/relaxed flags for an A/B test.
- **Unexpected speed or output:** compare warm runs with identical settings.
  At startup, look for a block that begins `N fast routes are off on ComfyUI …`:
  it names every route that left ComfyUI's code alone because the ComfyUI, Comfy
  Kitchen or PyTorch version is not one it was checked on. Those models keep the
  same output at stock speed; updating ComfyUI and the pack turns the routes back
  on. `ASFP8_ATTN_DEBUG=1` logs attention routing and `ASFP8_EXEC_TRACE=1`
  provides node timing. Keep these off for normal use.
- **High memory use:** keep SeedVR2 scheduling safeguards enabled; test small
  clips first. A text encoder larger than max(16 GiB, 30% of RAM) stays on the
  CPU, memory-mapped as in unpatched ComfyUI, so MiniMax-H3-Image fits a 48 GB
  Mac (about 26 GiB at 4 MP, 28 GiB at 16 MP); `ASFP8_TE_MPS_MAX_GB` changes
  that limit. SOL's temporary-buffer budget is configurable in the advanced
  node; Auto is the default. Raising it can increase peak memory.
- **Removing the pack:** stop ComfyUI and remove its folder from `custom_nodes`.
  Restart to remove patches. Packages installed into the shared environment
  remain installed; restore previous versions using the setup journal if needed.

Before sharing logs/workflows, remove API keys, personal paths and confidential
prompts/media. Prompt Studio references are sent to the configured LLM endpoint;
choose an endpoint you trust. [All environment variables](docs/settings.md).

## Environment variables

See the [SDForcer and packed text settings](integrations/m5_comfy050/README.md#precision-and-compatibility)
for the optional CPU ray routine, W3 and the low-memory 16-row verifier.

Most workflows need none. The main controls are `ASFP8_NATIVE=0` (automatic native
groups), `ASFP8_SETUP_KEEP_TORCH=1` (installer opt-out) and `ASFP8_AUTOFIX=0`
(prerequisite helper). Per-model switches and experimental modes are documented
in the [complete settings reference](docs/settings.md).
For the new Flux.3 paths, `ASFP8_FLUX3_FAST=0` restores the preceding pack;
[Flux.3 controls](docs/flux3.md) also separate prompt caching, sampling caching
and each fusion.
For MOSS-Image, `ASFP8_MOSS_FAST=0` restores its preceding execution;
[MOSS controls](docs/moss-image.md) separate each fusion, exact attention and
bounded sampling caches.

## Documentation and release checks

- [Benchmark index and historical experiments](benchmarks/README.md)
- [Kernel/compatibility implementation](docs/kernel-reference.md)
- [RefMod compatibility](docs/h3-refmod-compatibility.md)
- [Attribution audit](docs/release-attribution.md) and [privacy audit](docs/privacy-audit.md)
- [Release-candidate changes and validation](CHANGELOG.md)

## Credits

Built from Paweł Mazurkiewicz's **ComfyUI-AppleSilicon-FP8** and **mtlflashattn**,
with adapted/reference work from **Cider/Mininglamp**, **CCV/Liu Liu**, **PyTorch**,
**MLX/Apple**, **ComfyUI/Comfy Org**, **Comfy Kitchen/Kijai**, **SeedVR/ByteDance**,
**MotionCache/starsFriday**, **Spectrum/xmarre**, **h3.c/Salvatore Sanfilippo**,
**Sol-Attn/NVIDIA**, **LBH-123-AI's H3 upscaler**, **MLX-DLSS/MLX Swift** and
**DLSSMac/Mappsnet7**. The December update draws on
[piFlow by Hansheng Chen](https://github.com/Lakonik/ComfyUI-piFlow),
[Spark-H3](THIRD_PARTY_NOTICES.md#spark-metal-for-minimax-h3),
[mesmerlord's MAGI-2 wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)
and [alisson-anjos's UniPC2 implementation](integrations/magi2/UNIPC.md#implementation-and-tests).

[Full author/project credits](docs/credits.md) ·
[Source inventory and required notices](THIRD_PARTY_NOTICES.md).

## Special thanks

**Neat**, for collaboration on this project and a generous financial donation.

## License

The Apple Silicon pack, including bundled Spectrum, uses
[GPL-3.0](LICENSE). Spectrum retains its GPL-3.0-or-later terms; original project code retains its
[MIT notices](third_party/original-FP8-MIT.txt). See [third-party attribution](THIRD_PARTY_NOTICES.md)
for the licenses and provenance of bundled components.

The separate [MAGI-2 companion](integrations/magi2/README.md) carries the
[MAGI agreement](integrations/magi2/LICENSE), [notices](integrations/magi2/NOTICE)
and [modification record](integrations/magi2/MODIFIED.md).
