# Apple Silicon workflows for ComfyUI 0.50

The installer starts with **01 ImageSR**, **05 Tatami**, **12 H3 Character Swap**
and **15 Wan ID-V2V**. Each demonstrates a control supplied by this pack.
Three additional graphs cover text-driven materials, an H3 LoRA stack and
Forecast Cache. The numbers match the original benchmark reports.

[Workflow files](workflows/) · [Demo inputs](input/M5-Demos/) · [Model list](models.md) ·
[Measurements](../../benchmarks/m5-ultra-comfy050-models-dec29.md) ·
[Compatibility with `507b5830`](../../benchmarks/m5-ultra-comfy050-dec31.md)

## How to use the examples

1. Install the [Apple Silicon node pack](../../README.md#installation) and
   select a workflow. For a first check, **01** needs just two files.
   The [manifest](manifest.json) lists the weights and inputs for each example.
2. Run the installer from this directory. Set the paths to those used by
   your ComfyUI launcher. These commands preview and then install **01**.
3. Restart ComfyUI after updating the node pack and refresh the browser.
   Open **Workflows → 01 M5 Ultra - ComfyUI 0.50**. Results go to **M5-Tests**
   under the active output directory.

```sh
MODELS="/path/to/models"
WORKFLOWS="/path/to/ComfyUI/user/default/workflows"
INPUT="/path/to/input"
python3 install_examples.py --models "$MODELS" --workflows "$WORKFLOWS" --input "$INPUT" --only 1
python3 install_examples.py --models "$MODELS" --workflows "$WORKFLOWS" --input "$INPUT" --only 1 --apply
```

Omit `--only 1` for the four starters, use `--only 5 6` for both Tatami
graphs or add `--all-workflows` for all seven. The installer copies only
the selected inputs. It leaves identical files alone and stops if a file
differs. You can also copy the [inputs](input/) manually and drop a visual
JSON file onto the canvas. [API graphs](api/) are separate.

The installer works offline. With `--models` it checks names, sizes and tensor
counts. Add `--sha256` for a full read of the selected weights. The default
four graphs reference 26 files (109.58 GiB). All seven reference 29 files
(149.74 GiB). If model categories are on separate volumes, use the manifest
to check paths and omit `--models` when copying.

## Choose acceleration

**Settings → Apple Silicon → Attention → INT8 Metal Dense Attention** is off initially. Enable it for long, compatible attention calls in newly queued jobs. The [attention guide](../../docs/int8-attention.md) explains the cutoffs, how to check the log and how to opt out per model. Quantization can change output even with a fixed seed. The [matched tests](../../benchmarks/m5-ultra-dense-default.md) measure the difference with the same weights.

- **Wan Acceleration · Simple** in **15** can follow the setting, force Standard Apple or request Dense Metal · INT8. Use the same graph for a matched comparison.
- **H3 Acceleration · Simple** in **12** is before the LoRA loaders. Downstream LoRA mode applies to both Turbo branches. **13** selects Forecast Cache from Temporal cache. For Spark, set Temporal cache and Token reduction to Off, then pick a Spark Metal percentage under Attention acceleration. Use a standard text-to-video workflow with audio for Spark.
- **Tatami Acceleration · Simple** in **05** and **06** sets all five maps with Adapter mode. Open the advanced inputs to override individual maps. For example, set Adapter mode to Runtime · fast and Height to Merged. This choice controls adapter application independently of attention.

## What to run

| Number | Example | Useful controls |
|---|---|---|
| 01 | Kandinsky ImageSR 2.0 | Choose 2× for the sample owl. Use 4× and enable tiled processing with a 1024 px tile for the larger test. **M5 precision** selects fast INT8 or stock W8A16 math for this sampler only. |
| 05, 06 | Tatami | Image or H3 text to base color, ambient occlusion, height, normal and roughness. Runtime adapters save time and may change map values. Height is 16-bit. For a repeating input try `M5-Demos/mosaic.png`. A tileable convolution cannot guarantee matching edges on an arbitrary photo. |
| 11 | H3 Character Swap 1.5 | Select one portrait and one continuous shot. Turbo chooses the character and four-step adapter stack. With Turbo off the workflow uses the character adapter alone. The fast runtime calculation can differ from a merged adapter. |
| 12 | H3 Character Swap with upscale | Adds Dense Metal attention on eligible visual references and the learned BF16 latent upscaler with a second sampling pass. Turn off upscale for one pass. Select **Off** under Attention acceleration to opt out of automatic INT8. |
| 13 | H3 Forecast Cache | Threshold 0.20, maximum two consecutive skips, SOL attention. Set Temporal cache to **Off** to compare without forecasting. Keep the same seed and SOL selection. This example uses the INT8 video VAE. |
| 15 | Wan 2.1 ID-V2V | Supply a source clip and a restyled first frame. Width and height should be multiples of 16. Use 4n + 1 frames. The supplied example uses 81 frames at the source rate, with no audio. Workflow 15 starts with **Dense Metal · INT8**. Choose **Standard Apple** there to compare with the global switch on. |

## Precision and compatibility

- **INT8 ConvRot** describes how a checkpoint is stored. The selected model, operator, device and precision determine whether a layer uses native W8A8, a W8A16 product, or an unpacked floating-point matrix. Dense INT8 attention is a separate choice. Selecting INT8 weights alone does not force attention quantization.
- The normal MPS router protects long videos on its subquadratic attention fallback. The guard reduces the query rows processed at once and retains every key. At the tested H3 size the original Apple GPU operation silently corrupted the output with larger tiles. Leave `ASFP8_SUBQUAD_GUARD` enabled. The faster attention routes keep their own implementations.
- For SDForcer, the MPS patch keeps double-precision geometry on the CPU. The native CPU ray routine requires Apple compiler tools. Without them the original CPU implementation is used. It can take longer. `ASFP8_SDFORCER_DDA=0` disables the native ray routine. `ASFP8_SDFORCER_MPS=0` disables the entire fix and may restore float64 failures on MPS.
- The direct text product supports packed W3 when its runtime checks match. `ASFP8_TEXTGEN_W3=0` declines W3. `ASFP8_TEXTGEN_M16=0` disables the wide direct kernel. `ASFP8_TEXTGEN_DIRECT_ROWS=1` forces the lower-memory verification route and can slow down generation. Leave these variables unset for automatic selection.
- The included local demo inputs were generated for this test. The pilot and mechanic are fictional. Use media and models for which you have the appropriate rights. Model licenses remain with their respective publishers.

## Sources

Adapted from [ComfyUI workflow templates](https://github.com/Comfy-Org/workflow_templates)
with Apple Silicon controls and local demo inputs. The [Wan ID-V2V authors](https://github.com/Eyeline-Labs/ID-V2V)
provide their own preprocessing pipeline. These examples follow ComfyUI's keyframe workflow.
See the [model file list](models.md) and [third-party notices](../../THIRD_PARTY_NOTICES.md).

The [December 29 report](../../benchmarks/m5-ultra-comfy050-models-dec29.md)
also covers core workflows such as DFlash and SDForcer. Their compatibility
fixes load with the pack and need no added workflow nodes.
