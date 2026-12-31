# ComfyUI 0.50.0 compatibility on M5 Ultra

**31 December 2026** · [`507b5830`](https://github.com/Comfy-Org/ComfyUI/commit/507b58302b1a4c466d64be50aca5173c88c30da6) · 25 commits after v0.50.0

All 16 Apple Silicon node definitions and all 12 optional MAGI-2 definitions
matched the [December 29 build](m5-ultra-comfy0500-dec29.md). The two builds
also logged the same 57 Apple Silicon startup messages. No additional fast
path switched off during startup. This check covers local node registration,
graph export, synthetic operations and tests. The last 35-case render and
timing pass used [`cf82f2ac`](https://github.com/Comfy-Org/ComfyUI/commit/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733).

[Recorded results](data/comfy050-compat-dec31.json) · [Seven upstream commits](https://github.com/Comfy-Org/ComfyUI/compare/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733...507b58302b1a4c466d64be50aca5173c88c30da6)

## What changed in ComfyUI

We tested `cf82f2ac` with Manager 4.7 and `507b5830` with both Manager 4.7
and 4.8. Each isolated profile registered the same 1,121 offline node IDs.
Only ImageInvert and Morphology changed their local schemas after normalizing
the order of supported video extensions. Both can now accept masks. The image
checks produced the same pixels, and both updated profiles passed the mask
check. We made no partner API requests.

The tested Mac had 80 GPU cores, 256 GiB of unified memory, macOS 27.0.1,
PyTorch 2.15.0, torchvision 0.29.2, Comfy Kitchen 0.2.45 and frontend 1.62.4.
Both cores identify themselves as 0.50.0. Use the commit ID when comparing
installations.

## Workflow checks

The final library contains **60 visual graphs with Apple Silicon or MAGI-2
Metal controls**. We installed the staged files in a clean copy of `507b5830`
with only this pack, its companion and bundled core nodes. The template picker
listed five main graphs. The optional installers added four model examples
and four MAGI-2 graphs to the user library. All 13 starters and all 47
additional graphs loaded and exported in the browser. The queue stayed empty.

The first export revealed that three older graphs omitted positional widgets.
In MotionCache and both Spectrum examples the sampler fell back to Euler,
the step count became one and video bit depth reverted to automatic. Restoring
the widget data and the audio port fixed all three. We exported the graphs
again and checked the 42 that have corresponding API files. Every supplied
input and link agreed after matching node IDs and accounting for omitted
defaults. [Workflow regression tests](../tests/test_workflow_library.py)

### Earlier comparison across builds

Before organizing the library, we opened 81 visual workflows in the ComfyUI
frontend on each core and exported their prompts with queue submission blocked.
Of those, 79 produced the same requests on both builds. That includes all
31 MAGI-2 graphs, all 20 model examples, 17 H3 and pi-H3 comparisons and
11 of the 13 other graphs. The Direct3D-V3 viewport needed time to initialize.
Its request matched in three subsequent checks. All 305 MAGI-2 links and the
Euler and UniPC2 sampler selections were preserved.

The two historical SPEED examples require the separate ComfyUI-MiniMax-H3-SPEED
extension. Its sampler and calibration nodes were absent on both builds.
See the [workflow guide](../workflows/README.md) for the current layout.

## Test results on the updated core

| Check | Result |
|---|---|
| Package test suite | 2,670 passed in the initial check. The release suite added four workflow tests and finished with 2,674 passed, 297 skipped. |
| Opt-in native Metal subset, including H3 Spark and SOL | 518 passed, overlaps the package suite |
| Frontend unit tests | 28 passed |
| ComfyUI image and color tests | 12 passed |
| H3 Spark on M5 | 58 passed with `H3_SPARK_GPU=1`, including tests also counted in the package suite |
| MAGI-2 wrapper | 64 passed in the initial subset. Full discovery finished with 115 passed, 6 skipped. |
| MAGI-2 Spark | Numerical, grouping, dense suffix and replay checks passed |

The tests did not time new video generations. See the [render regression](m5-ultra-comfy0500-dec29.md)
for warm timings, the Lanczos change and the old-seed compatibility switch.
