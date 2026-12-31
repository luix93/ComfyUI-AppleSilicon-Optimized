"""Per-workflow hooks for the BF16 path. Runtime extraction uses the local PyTorch headers."""

import hashlib
import json
import logging
import os
import platform
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import torch

HERE = Path(__file__).parent
REV = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
log = logging.getLogger(__name__)


def supported():
    return (
        torch.version.git_version == REV
        and hasattr(torch.mps, "compile_shader")
        and "PYTORCH_MPS_PREFER_METAL" not in os.environ
        and not torch.are_deterministic_algorithms_enabled()
        and platform.mac_ver()[0] == "27.0.1"
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M5 Ultra"
    )


@lru_cache(maxsize=4)
def compatible_backend(package):
    """Changes to the reference rounding, routing or group splitting require new comparisons."""
    try:
        folder = Path(import_module(package + ".stream").__file__).resolve().parent
        expected = json.loads((HERE / "backend.json").read_text())
        for name, digest in expected.items():
            tested = digest if isinstance(digest, list) else [digest]
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() not in tested:
                log.warning("MAGI-2 BF16 reference has changed in %s", name)
                return False
    except (OSError, ImportError, ValueError, TypeError):
        return False
    return True


def _header(name, digest):
    source = (Path(torch.__file__).parent / "include/ATen/native/mps/kernels" / name).read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise RuntimeError(f"Untested PyTorch header {name}")
    return source.decode()


@lru_cache(maxsize=1)
def attention_lib():
    # Keep PyTorch's original 16x32 products, row operations and reduction order.
    pf = _header("PrefillAttention.h", "2aa9d742853715421cbbd977bc18aaa4f8a1e1995c7e919fe9c8fe7500abb637")
    mpp = _header("MppAttention.h", "5ec66e344bfd8d6c7fa14a144671e1e93fbbedf63664a6c7abad71d4f9d54956")
    base = mpp[mpp.index("#define MPP_PRAGMA_UNROLL") : mpp.index("// Flash-attention prefill via")]
    for x in ("ct_a", "ct_b"):
        # Strip the thread address-space qualifier for the Metal 4.1 SDK.
        base = base.replace(
            f"decltype({x})", f"mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype({x})>"
        )
    return torch.mps.compile_shader(
        "\n".join(
            [
                "#include <metal_stdlib>",
                "#include <metal_simdgroup>",
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
                "#include <c10/metal/utils.h>",
                "using namespace metal;",
                pf[
                    pf.index("#define PREFILL_CONST") : pf.index(
                        "template <\n    typename T,\n    short BROWS,"
                    )
                ],
                pf[pf.index("struct MaxOp") : pf.index("struct DivOp")],
                base,
                (HERE / "attention.metal").read_text(),
            ]
        )
    )


@lru_cache(maxsize=1)
def product_lib():
    return torch.mps.compile_shader(
        "\n".join(
            (HERE / f"{name}.metal").read_text() for name in ("experts", "rotation", "fusion", "reduction")
        )
    )


@lru_cache(maxsize=1)
def _lookup(device):
    # Complete BF16 input domain, no interpolation or lower-precision activation.
    lut = torch.empty(65536, dtype=torch.float32, device=device)
    product_lib().lookup(lut, threads=(65536,), group_size=(256,))
    return lut


def _bf16(x, shape):
    return (
        x.shape == shape
        and x.dtype == torch.bfloat16
        and x.device.type == "mps"
        and x.is_contiguous()
        and x.storage_offset() % 4 == 0
    )


def _table(counts, device):
    start = 0
    tiles = []
    for i, c in enumerate(counts):
        end = start + c
        tiles.extend((r, end, i) for r in range(start, end, 64))
        start = end
    return torch.tensor(tiles, device="cpu", dtype=torch.int32).to(device, non_blocking=True)


class _Bank:
    """One packed 64-expert slice owned by one call of _run_expert_batch.

    A batch may have several 65,536-row windows. Only its first eligible
    window expands these weights. Never keep them on the node or between jobs.
    """

    __slots__ = ("q", "scale", "weight")

    def __init__(self, q, scale):
        self.q = q
        self.scale = scale
        self.weight = None

    def allocate(self):
        self.weight = self.q.new_empty((*self.q.shape[:-1], 2 * self.q.size(-1)), dtype=torch.bfloat16)
        return self.weight


def _pipeline(lib, x, gate, down, rotated, table, lut, matrix):
    # Gates have eight 256-channel blocks per output half. Decode the first
    # pair, then run two stages with disjoint read/write ranges in each.
    wg, wd = gate.allocate(), down.allocate()
    lib.prime_gate(gate.q, gate.scale, wg, threads=(64 * 2 * 2 * 256 * 512 // 8,), group_size=(256,))
    for stage, source, columns, decoders in ((0, gate, 2, 768), (1, down, 6, 512)):
        groups = 2 * len(table) * columns + decoders
        lib.expand_joined(
            x,
            wg,
            rotated,
            table,
            lut,
            matrix,
            source.q,
            source.scale,
            wd,
            stage,
            threads=(128 * groups,),
            group_size=(128,),
        )
    return wg, wd


class Native:
    def __init__(self, package):
        self.stream = import_module(package + ".stream")
        self.mps = import_module(package + ".mps")
        self.weights = import_module(package + ".weights")
        self.original = import_module(package + ".attention")._mps_sdpa

    def attention(self, q, k, v, sinks):
        n = len(q)
        if not (
            64 <= n <= 65536
            and _bf16(q, (n, 64, 128))
            and _bf16(k, (n, 8, 128))
            and _bf16(v, (n, 8, 128))
            and sinks.shape == (64,)
            and sinks.device == q.device
            and sinks.dtype == torch.float32
            and not torch.is_grad_enabled()
        ):
            return self.original(q, k, v, sinks)
        lib = attention_lib()
        tiles = n // 32 + 1
        kp = k.new_empty((8, tiles, 32, 128))
        vp = torch.empty_like(kp)
        out = torch.empty_like(q)
        lib.right_pair(k, v, kp, vp, n, 8, threads=(tiles * 512, 8), group_size=(128, 1))
        lib.native_sink(
            q,
            kp,
            vp,
            out,
            sinks.bfloat16().contiguous(),
            n,
            64,
            8,
            128**-0.5,
            threads=(((n + 15) // 16) * 128, 16),
            group_size=(128, 1),
        )
        return out

    def prepare(self, q, scale):
        if (
            q.shape in ((64, 4096, 256), (64, 512, 1024))
            and q.is_contiguous()
            and q.storage_offset() % 4 == 0
            and q.device.type == "mps"
            and q.dtype == torch.int8
            and scale.shape == q.shape[:-1]
            and scale.is_contiguous()
            and scale.dtype == torch.float32
            and scale.device == q.device
        ):
            return _Bank(q, scale)
        return self.stream.unpack("convrot_w4a4", [q, scale])

    def _weight(self, bank):
        if not isinstance(bank, _Bank):
            return bank
        if bank.weight is None:
            bank.weight = self.stream.unpack("convrot_w4a4", [bank.q, bank.scale])
        return bank.weight

    def linear(self, matrix, begin, end, device):
        # Materialize a single bounded weight directly, without copying each
        # 16M-element piece into a second tensor. Keep the same torch.mm.
        if (
            device.type == "mps"
            and matrix.fmt == "convrot_w4a4"
            and not matrix.bank
            and 0 < (end - begin) * matrix.shape[-1] <= 32768 * 6144
        ):
            return self.prepare(*(x.to(device) for x in matrix.read(begin, end)))
        return None

    __call__ = linear

    def layer_plan(self, ctx, options, hidden, index):
        from .projections import plan

        return plan(self, ctx, options, hidden, index)

    def grouped(self, x, w, groups):
        return self.stream.grouped_mm(x, self._weight(w), groups)

    def activated_down(self, pair, down, groups):
        s = self.stream
        return s.grouped_mm(s.rotate(s.swiglu7(pair)), self._weight(down), groups)

    def _range(self, counts, start, end):
        rows = []
        cursor = 0
        for c in counts:
            rows.append(max(0, min(cursor + c, end) - max(start, cursor)))
            cursor += c
        return self.stream.prepare_groups(rows)

    def expert(self, head, take, gate, down, groups, out):
        n = len(take)
        e = len(groups.counts)
        pipeline = (
            isinstance(gate, _Bank)
            and isinstance(down, _Bank)
            and gate.weight is None
            and down.weight is None
            and e == 64
            and gate.q.shape == (64, 4096, 256)
            and down.q.shape == (64, 512, 1024)
            and n >= 8192
        )
        if not pipeline:
            gate, down = self._weight(gate), self._weight(down)
        if not (
            0 < n <= 65536
            and groups.rows == n
            and 0 < e <= 128
            and (pipeline or (_bf16(gate, (e, 4096, 512)) and _bf16(down, (e, 512, 2048))))
            and _bf16(out, (n, 512))
            and _bf16(head, (len(head), 512))
        ):
            raise ValueError("Unexpected MAGI-2 indexed expert layout")
        x = head.index_select(0, take)
        # Match the wrapper's 2048 x 8 row slicing at a PyTorch kernel boundary.
        # When 1..32 rows remain, the installed grouped_mm switches reduction.
        tail = n % 16384
        limit = n - tail if 0 < tail <= 32 else n
        if limit:
            counts = groups.counts if limit == n else self._range(groups.counts, 0, limit).counts
            table = _table(counts, x.device)
            lut = _lookup(x.device)
            # Each gate threadgroup rotates 32 rows in 16 KiB of local storage.
            # Two groups share a table entry with the 64-row down projection.
            rotated = x.new_empty((limit, 2048))
            matrix = self.weights._hadamard(x.device, x.dtype)
            lib = product_lib()
            if pipeline:
                gate, down = _pipeline(lib, x, gate, down, rotated, table, lut, matrix)
            else:
                lib.joined(
                    x,
                    gate,
                    rotated,
                    table,
                    lut,
                    matrix,
                    threads=(128 * 8, 2 * len(table)),
                    group_size=(128, 1),
                )
            lib.group_product(rotated, down, out, table, threads=(128 * 4, len(table)), group_size=(128, 1))
        if limit != n:
            part = self._range(groups.counts, limit, n)
            pair = self.grouped(x[limit:], gate, part)
            out[limit:].copy_(self.activated_down(pair, down, part))


@lru_cache(maxsize=4)
def provider(package):
    return Native(package)
