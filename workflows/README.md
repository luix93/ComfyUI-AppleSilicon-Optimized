# Choose a workflow

Open the template picker in ComfyUI and look for **ComfyUI-AppleSilicon-Optimized**.
These five templates each demonstrate an Apple Silicon node. You can also
drag a visual JSON file onto the canvas. Model files are separate.

| Start here | Use it for | Before you queue |
|---|---|---|
| [MiniMax H3 with Spark](h3_spark.json) | A 124-frame desk shot with audio, 20 steps at 480p | Load the [H3 models](../docs/pi-h3.md#models). The **Simple** node starts at experimental Spark 12.5%. Switch attention to **Off** for standard attention. |
| [pi-H3 1.5 with Spark](pi_h3_4step_spark.json) | The same short scene in four steps | Add the [matching DWD adapter](../docs/pi-h3.md#models). For a two-step draft, select **2** and supply the two-step adapter. |
| [Prompt Studio](apple_silicon_prompt_studio.json) | Write or revise a prompt to use in another workflow | Set up a [compatible endpoint](../docs/prompt-studio.md), then connect the text outputs to your graph. |
| [Upscale an image](apple_silicon_vsr_neural_image.json) | Enlarge a photo or illustration 2× | Set up [Super Resolution](../docs/super-resolution.md), then select your image. |
| [Upscale a video](apple_silicon_vsr_neural_video.json) | Enlarge a clip 2× with its audio and frame rate | Set up [Super Resolution](../docs/super-resolution.md) and select your clip. Use RIFE separately for interpolation. |

Spark and dense INT8 can change the result at a fixed seed. The two H3
examples explicitly select Spark. Installing the pack leaves the global
[INT8 Metal Dense Attention preference](../docs/int8-attention.md) off.

## Optional workflow packs

The two offline installers have separate destinations. Run each only if
you want its examples. The numbers are stable, so saved links and comparisons
still refer to the same recipes. Both installers accept `--only` followed
by numbers or `--all-workflows`. Run the same command with the apply flag
shown in its guide once the preview looks right. Existing saved graphs stay
in place.

| Pack | Default examples | Available separately |
|---|---|---|
| [ComfyUI 0.50 models](../integrations/m5_comfy050/README.md) | **01** ImageSR precision, **05** Tatami adapters, **12** H3 Character Swap and upscale, **15** Wan ID-V2V | [All seven](../integrations/m5_comfy050/workflows/), including **06** text to material, **11** H3 LoRA stack and **13** Forecast Cache with SOL |
| [MAGI-2 for M5 Ultra](../integrations/magi2/README.md) | **15** optimized BF16, **25** spatial INT8 with RIFE, **28** Spark Euler, **30** Spark UniPC2 LogSNR | [Metal comparison library](../integrations/magi2/workflows/), including BF16 controls, other tile budgets, long clips, native 25 fps and **31** UniPC2 Shifted |

For a first check of ImageSR, use `--only 1` in the ComfyUI 0.50 installer.
For both eight-step MAGI-2 schedules, select `--only 30 31`. The
[solver comparison](../integrations/magi2/UNIPC.md) explains why LogSNR is
the starting example. MAGI-2 has [separate terms](../integrations/magi2/LICENSE).

## Reference library

- [Advanced graphs](advanced/) contain the single-node H3 control and
  MotionCache and Spectrum comparisons. The historical stock-only,
  third-party-only and SPEED examples have been retired.
- [H3 and pi-H3 comparisons](pi_h3/) vary duration, resolution, prompt format,
  step count and attention. The short four-step example formerly numbered **10**
  is now the [pi-H3 starter](pi_h3_4step_spark.json).
- [API exports](api/) are request payloads for scripts. The retained main pack
  `*.api.json` files moved from `workflows/` to `workflows/api/` with the same
  filenames. Update any local scripts that use the old paths.
  [ComfyUI 0.50 API files](../integrations/m5_comfy050/api/) and
  [MAGI-2 API files](../integrations/magi2/api/) stay with their respective packs.

ComfyUI [lists top-level JSON files](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/app/custom_node_manager.py#L94-L119)
in a custom node's workflow folder. Keeping API payloads and comparisons in
subfolders leaves only the five visual starters in the picker. If updating a
manual copy, replace the pack's old `workflows` folder after saving any custom
edits elsewhere. The ComfyUI user workflow folder is independent.
