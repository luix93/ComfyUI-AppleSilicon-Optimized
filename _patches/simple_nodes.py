"""Short controls for the installed Wan and Tatami workflows."""
from pathlib import PurePath

from comfy_api.latest import io

from . import attention_backend

FOLLOW = "Use ComfyUI setting"
STANDARD = "Standard Apple"
DENSE = "Dense Metal · INT8"
WAN_MODES = {FOLLOW: attention_backend.BACKEND_CURRENT, STANDARD: attention_backend.BACKEND_STANDARD,
             DENSE: attention_backend.BACKEND_INT8_AUTO}
MAPS = {"basecolor": "Base color", "roughness": "Roughness", "ao": "Ambient occlusion",
        "height": "Height", "normal": "Normals"}
INHERIT = "Use main mode"
RUNTIME = "Runtime · fast"
MERGED = "Merged"
LOADERS = {RUNTIME: "LoraLoaderBypassModelOnly", MERGED: "LoraLoaderModelOnly"}


class AppleSiliconWanSimple(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AppleSiliconWanSimple", display_name="Wan Acceleration · Simple",
            category="Apple Silicon/Wan", search_aliases=["Wan attention", "INT8 Metal"],
            description="Connect the model to both the scheduler and the sampler or guider. "
                        "Dense INT8 retains all keys but can change the video. Does not change model weights.",
            inputs=[io.Model.Input("model"),
                    io.Combo.Input("attention", options=list(WAN_MODES), default=FOLLOW,
                                   display_name="Attention", tooltip="Standard Apple opts out of automatic INT8. "
                                   "Dense Metal enables it for eligible calls even when the setting is off.")],
            outputs=[io.Model.Output(display_name="model")])

    @classmethod
    def execute(cls, model, attention=FOLLOW):
        if attention not in WAN_MODES:
            raise ValueError(f"Unknown Wan attention mode: {attention}")
        return io.NodeOutput(attention_backend.apply_attention_backend(model, WAN_MODES[attention]))


def tatami_files(available):
    """Use one registered file per map. Never guess between duplicate subfolders."""
    files = {}
    for key in MAPS:
        name = f"comfy_tatami_{key}.safetensors"
        matches = [f for f in available if PurePath(f).name == name]
        if name in matches:
            files[key] = name
        elif len(matches) == 1:
            files[key] = matches[0]
        elif not matches:
            raise ValueError(f"Missing Tatami adapter. Install {name} under models/loras.")
        else:
            raise ValueError(f"Multiple copies of {name}. Put your preferred copy directly under models/loras.")
    return files


class AppleSiliconTatamiSimple(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AppleSiliconTatamiSimple", display_name="Tatami Acceleration · Simple",
            category="Apple Silicon/Tatami", search_aliases=["Tatami LoRA", "Material maps"],
            description="Create five independent Tatami models from the same input at strength 1. "
                        "Runtime applies each adapter during inference. Merged changes the in-memory weights. "
                        "Map values can differ. Open advanced controls to override individual maps.",
            enable_expand=True,
            inputs=[io.Model.Input("model", raw_link=True),
                    io.Combo.Input("mode", options=list(LOADERS), default=RUNTIME, display_name="Adapter mode"),
                    *[io.Combo.Input(key, options=[INHERIT, *LOADERS], default=INHERIT,
                                     display_name=label, optional=True, advanced=True)
                      for key, label in MAPS.items()]],
            outputs=[io.Model.Output(display_name=label) for label in MAPS.values()])

    @classmethod
    def execute(cls, model, mode=RUNTIME, **overrides):
        import folder_paths
        from comfy_execution.graph_utils import GraphBuilder
        if mode not in LOADERS:
            raise ValueError(f"Unknown Tatami adapter mode: {mode}")
        files = tatami_files(folder_paths.get_filename_list("loras"))
        graph = GraphBuilder()
        results = []
        for key in MAPS:
            choice = overrides.get(key, INHERIT)
            if choice == INHERIT:
                choice = mode
            if choice not in LOADERS:
                raise ValueError(f"Unknown Tatami mode for {key}: {choice}")
            # Native nodes keep Comfy's per-loader cache and patcher semantics.
            adapter = graph.node(LOADERS[choice], key, model=model, lora_name=files[key], strength_model=1.0)
            results.append(adapter.out(0))
        return io.NodeOutput(*results, expand=graph.finalize())


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (AppleSiliconWanSimple, AppleSiliconTatamiSimple)}
NODE_DISPLAY_NAME_MAPPINGS = {name: cls.define_schema().display_name for name, cls in NODE_CLASS_MAPPINGS.items()}
