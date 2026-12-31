"""Experimental one-slice lookahead for the original BF16 selector. No changes to the process or wrapper."""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from importlib import import_module
import json
import logging
from pathlib import Path
import sys
import torch

log = logging.getLogger(__name__)
HERE = Path(__file__).parent


@lru_cache(maxsize=2)
def compiled(folder):
    files = (folder / "experts.metal", folder / "rotation.metal", HERE / "queued.metal")
    return torch.mps.compile_shader("\n".join(p.read_text() for p in files))


def recognized(k, native):
    try:
        checked = json.loads((HERE / "tested.json").read_text())
        folder = Path(k.__file__).resolve().parent
        stream = Path(native.stream.__file__)
        return hashlib.sha256(stream.read_bytes()).hexdigest() == checked["overlay"] and all(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
            for name, digest in checked["native"].items()
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


class Pending:
    """Bound to a single layer. Carry one down product only until the next slice or head reduction."""

    def __init__(self, owner):
        self.owner = owner
        self.native = owner.native
        self.k = owner.kernels
        self.lib = self.k.product_lib()
        self.pipeline = compiled(self.k.HERE)
        self.pending = None
        self.pairs = 0
        self.done = 0
        self.layer = None

    def finish(self):
        if self.pending is not None:
            data = self.pending
            self.pending = None
            self.lib.group_product(*data, threads=(128 * 4, len(data[-1])), group_size=(128, 1))
        self.done += 1
        if self.done == 16 and self.layer == 2:
            log.info("MAGI-2 BF16 completed %d combined down and input dispatches", self.pairs)

    def inputs(self, head, take, gate, fresh):
        n = len(take)
        if self.pending is None:
            x = head.index_select(0, take)
            if fresh:
                self.lib.prime_gate(gate.q, gate.scale, gate.weight, threads=(4194304,), group_size=(256,))
            return x
        data = self.pending
        self.pending = None
        x = head.new_empty((n, 512))
        # One group decodes 16,384 packed words or gathers 256 logical rows.
        groups = 4 * len(data[-1]) + (384 if fresh else 0) + (n + 255) // 256
        self.pipeline.piped_down(
            *data,
            gate.q,
            gate.scale,
            gate.weight,
            head,
            take,
            x,
            n,
            int(fresh),
            len(head),
            threads=(128 * groups,),
            group_size=(128,),
        )
        self.pairs += 1
        return x

    def expert(self, head, take, gate, down, groups, out):
        n = len(take)
        k = self.k
        if not (
            isinstance(gate, k._Bank)
            and isinstance(down, k._Bank)
            and len(groups.counts) == 64
            and groups.rows == n
            and 8192 <= n <= 65536
            and not 0 < n % 16384 <= 32
            and gate.q.shape == (64, 4096, 256)
            and down.q.shape == (64, 512, 1024)
            and k._bf16(head, (len(head), 512))
            and k._bf16(out, (n, 512))
            and take.device == head.device
            and take.dtype == torch.int64
            and take.is_contiguous()
            and (gate.weight is None) == (down.weight is None)
        ):
            # Disjoint output slices can be evaluated in either order. The
            # pending product will finish before its head's only reduction.
            return self.native.expert(head, take, gate, down, groups, out)

        fresh = gate.weight is None
        if fresh:
            gate.allocate()
            down.allocate()
        overlap = self.pending is not None
        x = self.inputs(head, take, gate, fresh)
        table = k._table(groups.counts, x.device)
        lut = k._lookup(x.device)
        matrix = self.native.weights._hadamard(x.device, x.dtype)
        rotated = x.new_empty((n, 2048))
        args = x, gate.weight, rotated, table, lut, matrix
        if fresh:
            run = self.pipeline.queue_expand if overlap else self.lib.expand_joined
            stages = (
                ((0, gate, 3, 640), (1, down, 5, 512)) if overlap else ((0, gate, 2, 768), (1, down, 6, 512))
            )
            for stage, source, columns, decoders in stages:
                total = 2 * len(table) * columns + decoders
                run(
                    *args,
                    source.q,
                    source.scale,
                    down.weight,
                    stage,
                    threads=(128 * total,),
                    group_size=(128,),
                )
        else:
            self.lib.joined(*args, threads=(128 * 8, 2 * len(table)), group_size=(128, 1))
        self.pending = rotated, down.weight, out, table


@lru_cache(maxsize=4)
def with_work(base):
    class Stage(base):
        def __init__(self, owner):
            super().__init__(owner.native)
            self.work = Pending(owner)

        def rotate_head(self, src):
            # The pinned stream passes this temporary tensor directly to the
            # expert hook, then calls reduce_head before the next head. This
            # keeps the scratch job-local, including on interruption. No state
            # is attached to model weights, graph nodes or cached input tensors.
            if self.work.pending is not None:
                raise RuntimeError("Attempted BF16 head switch before reduction")
            head = super().rotate_head(src)
            if head is not src and head.is_contiguous():
                head._magi2_expert_work = self.work
            return head

        def reduce_head(self, *args):
            self.work.finish()
            return super().reduce_head(*args)

    return Stage


@dataclass(eq=False)
class Adapter:
    kernels: object
    native: object

    def __call__(self, *args):
        return self.native(*args)

    def layer_plan(self, ctx, opts, hidden, index):
        plan = self.native.layer_plan(ctx, opts, hidden, index)
        if plan is None or not 2 <= index < 38 or self.native.weights._available_ram() < 28 * (1 << 30):
            return plan
        result = with_work(type(plan))(self)
        result.work.layer = index
        return result

    def expert(self, head, *args):
        work = getattr(head, "_magi2_expert_work", None)
        if not isinstance(work, Pending) or work.owner is not self:
            return self.native.expert(head, *args)
        return work.expert(head, *args)


class MAGI2QueuedMetal:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "select"
    DESCRIPTION = "Opt-in overlap of exact BF16 expert work. Use after the full BF16 node on the verified M5 Ultra wrapper."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"swap": ("MAGI2_SWAP",), "enabled": ("BOOLEAN", {"default": True})}}

    def select(self, swap, enabled=True):
        if not enabled:
            return (swap,)
        cls = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {}).get("MAGI2NativeMetal")
        if cls is None:
            raise ValueError("Enable MAGI2MacBF16 first.")
        kernels = import_module(cls.__module__ + ".kernels")
        package = type(swap).__module__.rsplit(".", 1)[0]
        if not kernels.supported() or not kernels.compatible_backend(package):
            log.warning(
                "MAGI-2 expert overlap requires the tested M5 Ultra wrapper. Keeping incoming settings."
            )
            return (swap,)
        native = kernels.provider(package)
        if not recognized(kernels, native):
            log.warning(
                "MAGI-2 expert overlap requires the verified stream patch. Keeping incoming settings."
            )
            return (swap,)
        expected = (native.prepare, native.grouped, native.activated_down, native.expert)
        if not (
            swap.mps_attention == native.attention
            and swap.mps_linear is native
            and swap.mps_reuse is None
            and swap.mps_experts == expected
            and swap.experts_per_batch == 64
            and swap.token_chunk == 2048
            and swap.fast_grouped_mm
            and not swap.mps_projection_rows
        ):
            raise ValueError(
                "Connect the BF16 node with all three switches on. Other selectors must be removed."
            )
        adapter = Adapter(kernels, native)
        log.info("MAGI-2 BF16 expert overlap enabled")
        return (replace(swap, mps_linear=adapter, mps_experts=(*expected[:3], adapter.expert)),)


NODE_CLASS_MAPPINGS = {"MAGI2QueuedMetal": MAGI2QueuedMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2QueuedMetal": "MAGI-2 · BF16 expert overlap"}
