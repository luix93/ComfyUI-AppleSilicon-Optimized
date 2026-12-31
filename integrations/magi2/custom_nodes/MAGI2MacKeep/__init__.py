"""Accelerate only the operations that are still BF16 or FP32 in an existing INT8 workflow."""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from importlib import import_module
import json
import logging
from pathlib import Path
import sys

log = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def modules():
    # ComfyUI's loader names modules by path. Use the actual registered node
    # to find its package. Resolve this only when the selector executes.
    nodes = sys.modules.get("nodes")
    mapping = getattr(nodes, "NODE_CLASS_MAPPINGS", {})
    cls = mapping.get("MAGI2NativeMetal")
    if cls is None:
        raise ValueError("Enable MAGI2MacBF16 before using the INT8 companion.")
    package = cls.__module__
    return import_module(package + ".kernels"), import_module(package + ".projections")


@lru_cache(maxsize=4)
def compatible(package, linear_module):
    try:
        kernels, _ = modules()
        if not kernels.supported() or not kernels.compatible_backend(package):
            return False
        pin = json.loads(Path(__file__).with_name("tested.json").read_text())
        folder = Path(import_module(linear_module).__file__).resolve().parent
        native = Path(kernels.__file__).resolve().parent
        if not all(
            hashlib.sha256((native / name).read_bytes()).hexdigest() == digest
            for name, digest in pin["native"].items()
        ):
            return False
        # The model wrapper must expose the opt-in projection hooks. Inspect
        # only code files deciding the numeric dispatch.
        stream = Path(import_module(package + ".stream").__file__)
        if hashlib.sha256(stream.read_bytes()).hexdigest() != pin["overlay"]:
            return False
        return all(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
            for name, digest in pin["dense"].items()
        )
    except (OSError, ImportError, ValueError, KeyError, TypeError, AttributeError):
        return False


@lru_cache(maxsize=4)
def build(base):
    class Shared(base):
        # The split projection was originally BF16, even with INT8 linear enabled.
        # Leave it on the wrapper's existing, unmodified projection path.
        prepare_split = False

        def __init__(self, native, linear, rows, original):
            super().__init__(native)
            self.projection_rows = rows
            self.linear = linear
            self.original = original

        def partitions(self, n, step):
            # Keep the original grouping when the wrapper already selected wide projections.
            return step if self.original == step else super().partitions(n, step)

        def __call__(self, *args):
            return self.linear(*args)

    return Shared


@dataclass(eq=False)
class Preserve:
    native: object
    linear: object
    projections: object
    wide: bool = True

    def __call__(self, *args):
        return self.linear(*args)

    def layer_plan(self, ctx, options, hidden, index):
        if options.mps_projection_rows not in (0, 8192):
            return None
        check = replace(options, mps_projection_rows=0)
        if self.projections.plan(self.native, ctx, check, hidden, index) is None:
            return None
        original = options.mps_projection_rows or options.token_chunk
        rows = original
        if self.wide and rows == 2048 and self.native.weights._available_ram() >= 26 * (1 << 30):
            rows = 8192
        return build(self.projections.Plan)(self.native, self.linear, rows, original)


class MAGI2SharedMetal:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "select"
    DESCRIPTION = (
        "Optional acceleration of the BF16 and FP32 parts of existing dense or spatial "
        "INT8 graphs. Keeps the selected INT8 math. Requires the matching BF16 stream patch."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"swap": ("MAGI2_SWAP",), "enabled": ("BOOLEAN", {"default": True})}}

    def select(self, swap, enabled=True):
        if not enabled:
            return (swap,)
        module = getattr(swap.mps_linear, "__module__", "")
        if not (
            module.endswith(".magi2_linear")
            and getattr(import_module(module), "prepare", None) is swap.mps_linear
            and swap.mps_attention is not None
            and swap.mps_experts is not None
            and swap.experts_per_batch == 64
            and swap.token_chunk in (2048, 8192)
            and swap.mps_reuse is None
            and swap.fast_grouped_mm
            and not swap.mps_projection_rows
        ):
            raise ValueError(
                "Use MAGI-2 Metal options with INT8 attention, experts and linear on, reuse off, 64 experts and a 2048 or 8192 chunk."
            )
        root = module.rsplit(".", 1)[0]
        expert = import_module(root + ".magi2_expert")
        attention = swap.mps_attention
        if not (
            (
                attention is import_module(root + ".magi2_dense").attention
                or type(attention) is import_module(root + ".tiles").VideoTiles
            )
            and swap.mps_experts
            == (expert.expand, expert.project, expert.project_glu, expert.project_indexed)
        ):
            raise ValueError(
                "The attention and expert kernels must come from the same MAGI-2 Metal selector."
            )
        package = type(swap).__module__.rsplit(".", 1)[0]
        if not compatible(package, module):
            log.warning(
                "MAGI-2 INT8 companion needs the tested M5 Ultra wrapper, stream patch and INT8 code. Keeping incoming settings."
            )
            return (swap,)
        kernels, projections = modules()
        plan = Preserve(kernels.provider(package), swap.mps_linear, projections)
        log.info("MAGI-2 M5 Ultra shared BF16 and FP32 kernels enabled for existing INT8 settings")
        return (replace(swap, mps_linear=plan),)


NODE_CLASS_MAPPINGS = {"MAGI2SharedMetal": MAGI2SharedMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2SharedMetal": "MAGI-2 · Accelerate existing INT8"}
