"""An immutable per-layer plan for the optional stream hooks on the pinned MPS build."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .kernels import _bf16, product_lib, _lookup

BASE = 2048


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _fp32(a, shape):
    return a.shape == shape and a.is_contiguous() and a.device.type == "mps" and a.dtype == torch.float32


def _aligned(w):
    # The stream starts on a page boundary. For routed layer files 2..9 the
    # FP32 banks start 8 bytes past a 16-byte boundary. Realign only these
    # small weights, never the large input, output or expert activations.
    return w.clone() if w.storage_offset() % 4 else w


def plan(native, ctx, options, hidden, index):
    # The additional FP32 logits and projection batches are bounded. Leave the
    # caller's memory policy and its original chunk size alone under pressure.
    n = len(hidden)
    if (
        8192 <= n <= 65536
        and n == ctx.valid
        and ctx.identity_order
        and len(ctx.sizes) == 3
        and min(ctx.sizes) >= 0
        and sum(ctx.sizes) == n
        and options.token_chunk == BASE
        and not options.mps_projection_rows
        and 0 <= index < 40
        and _bf16(hidden, (n, 24576))
        and native.weights._available_ram() >= 20 * (1 << 30)
    ):
        return Plan(native)
    return None


class Plan:
    projection_rows = 8192
    prepare_split = True

    def __init__(self, native):
        self.native = native

    def __call__(self, *args):
        return self.native.linear(*args)

    @staticmethod
    def partitions(n, step):
        # Even 1..32 residual rows can select a different MPS product. Keep
        # each modality's last partial 2048-row batch exactly as it was.
        if step <= BASE or n <= BASE or not n % BASE:
            return step
        whole = n // BASE * BASE
        parts = [step] * (whole // step)
        if whole % step:
            parts.append(whole % step)
        return parts + [n - whole]

    @staticmethod
    def attention_gate(a, rows, sizes, out):
        n = len(rows)
        mod = a.linear_g.num_modality
        if not (
            n >= BASE
            and n in sizes
            and mod in (1, 3)
            and _bf16(rows, (n, 6144))
            and _fp32(a.linear_g.weight, (mod * 64, 6144))
            and _fp32(out, (n, 64))
        ):
            return False
        full = n // BASE * BASE
        idx = sizes.index(n)
        w = _aligned(a.linear_g.weight).view(-1, 64, 6144)[idx if mod > 1 else 0]
        _library().attention_gate(rows, w, out, full, threads=(2 * full, 1, 1), group_size=(64, 1, 1))
        out[:full].sigmoid_()
        if full < n:
            tail = list(sizes)
            tail[idx] = n - full
            out[full:].copy_(a.linear_g(rows[full:].float(), tail).sigmoid_())
        return True

    def route_heads(self, src, routing, bias, scale):
        n = len(src)
        if not (
            8192 <= n <= 65536
            and _bf16(src, (n, 16, 512))
            and _fp32(routing, (16, 256, 512))
            and _fp32(bias, (16, 256))
        ):
            return self.native.mps.route_heads(src, routing, bias, scale)
        routing = _aligned(routing)
        soft = src.new_empty((16, n, 256), dtype=torch.float32)
        _library().route_logits(
            src, routing, soft, n, threads=(64 * ((n + 31) // 32), 4, 16), group_size=(64, 1, 1)
        )
        soft.sigmoid_()
        ids = (soft + bias[:, None, :]).topk(8, dim=-1).indices
        weights = F.normalize(soft.gather(2, ids), p=1, dim=-1, eps=1e-12) * scale
        del soft
        flat = ids.view(16, -1)
        # 256 expert IDs fit exactly in uint8. Keep stable order within each
        # expert, and use the original int64 indices for the histogram.
        order = flat.byte().argsort(stable=True, dim=-1)
        sorted_w = weights.view(16, -1).gather(1, order)
        tokens = order // 8
        counts = torch.zeros(16, 256, dtype=torch.int32, device=src.device)
        counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int32))
        return list(zip(tokens, sorted_w, order, counts.tolist(), strict=True))

    def _project(self, x, weight):
        n = len(x)
        moment = x.new_empty((n, 1), dtype=torch.float32)
        self.native.mps._library().magi_moment(x, moment, 6144, threads=(n * 32,), group_size=(256,))
        inv = torch.rsqrt(moment + 1e-6)
        result = x.new_empty((n, 24), dtype=torch.float32)
        parts = x.new_empty((8, n, 24), dtype=torch.float32)
        lib = _library()
        lib.normalized_product(x, weight, parts, inv, n, threads=(n, 8), group_size=(32, 1))
        lib.serial(parts, result, threads=(n * 6,), group_size=(256,))
        return result

    def residual_input(self, branch, h, ctx, post, res, x):
        proj = branch.proj
        mod = proj.num_modality
        if not (
            mod in (1, 3)
            and _fp32(proj.weight, (24 * mod, 24576))
            and branch.n == 4
            and _bf16(h, (len(h), 4, 6144))
            and _bf16(x, (len(h), 6144))
        ):
            return False
        offset = 0
        for i, n in enumerate(ctx.sizes):
            whole = n // BASE * BASE
            end = offset + whole
            if whole:
                piece = slice(offset, end)
                w = _aligned(proj.weight).view(-1, 24, 24576)[i if mod > 1 else 0]
                raw = self._project(h[piece].flatten(1), w)
                pre, u, r = (raw + branch.bias).split([4, 4, 16], dim=-1)
                coeff = torch.sigmoid(pre).bfloat16().contiguous()
                post[piece].copy_((2 * torch.sigmoid(u)).bfloat16())
                res[piece].copy_(torch.softmax(r.view(-1, 4, 4), dim=-1) + branch.EPS)
                self.native.mps._library().mix_pre(
                    h[piece], coeff, x[piece], 1536, threads=(whole * 1536,), group_size=(256,)
                )
            if n > whole:
                piece = slice(end, offset + n)
                sizes = [0 for _ in ctx.sizes]
                sizes[i] = n - whole
                post[piece], res[piece], x[piece] = branch.pre(
                    h[piece], SimpleNamespace(sizes=sizes), defer=True
                )
            offset += n
        return True

    def _rotate(self, op, x, factor, y, *extra):
        matrix = self.native.weights._hadamard(x.device, x.dtype)
        blocks = y.numel() // 256
        op(
            x,
            factor,
            matrix,
            y,
            y.shape[1] // 4,
            blocks * 64,
            *extra,
            threads=(64 * ((blocks + 15) // 16),),
            group_size=(64,),
        )
        return y

    def activate(self, pair):
        n = len(pair)
        d = pair.shape[-1] // 2
        if d not in (2048, 16384) or not _bf16(pair, (n, 2 * d)) or not 64 <= n <= self.projection_rows:
            return None
        return self._rotate(product_lib().rotate_glu, pair, _lookup(pair.device), pair.new_empty((n, d)))

    def gate_output(self, x, gates):
        n = len(x)
        if not (64 <= n <= self.projection_rows and _bf16(x, (n, 64, 128)) and _fp32(gates, (n, 64))):
            return None
        return self._rotate(product_lib().rotate_attention, x, gates, x.new_empty((n, 8192)))

    def rotate_head(self, x):
        if not (
            x.device.type == "mps"
            and x.dtype == torch.bfloat16
            and x.shape == (len(x), 512)
            and x.stride() == (8192, 1)
            and x.storage_offset() % 4 == 0
            and 8192 <= len(x) <= 65536
        ):
            return self.native.stream.rotate(x)
        return self._rotate(product_lib().rotate_expert, x, _lookup(x.device), x.new_empty(x.shape))

    def reduce_head(self, acc, weights, order, dst):
        n = len(dst)
        if not (
            8192 <= n <= 65536
            and _bf16(acc, (n * 8, 512))
            and _fp32(weights, (n * 8,))
            and order.dtype == torch.int64
            and order.device == acc.device
            and order.shape == (n * 8,)
            and order.is_contiguous()
            and dst.shape == (n, 512)
            and dst.device == acc.device
            and dst.dtype == acc.dtype
            and dst.stride() == (8192, 1)
            and dst.storage_offset() % 4 == 0
        ):
            return False
        lib = product_lib()
        pos = acc.new_empty((n * 8,), dtype=torch.int32)
        lib.invert(order, pos, threads=(n * 8,), group_size=(256,))
        lib.rank8(pos, threads=(n,), group_size=(256,))
        lib.aggregate(acc, pos, weights, dst, 2048, threads=(n * 128,), group_size=(256,))
        return True

    def normalized_mlp(self, module, x, ctx):
        norm = module.pre_norm
        mod = norm.num_modality
        if not (
            _bf16(x, (len(x), 6144))
            and mod in (1, 3)
            and norm.eps == 1e-6
            and norm.out_dtype in (None, torch.bfloat16)
            and _fp32(norm.weight, (mod * 6144,))
        ):
            return None
        y = torch.empty_like(x)
        offset = 0
        for i, n in enumerate(ctx.sizes):
            whole = n // BASE * BASE
            end = offset + whole
            if whole:
                z = x[offset:end]
                scale = _aligned(norm.weight).view(-1, 6144)[i if mod > 1 else 0]
                moment = z.new_empty((whole, 1), dtype=torch.float32)
                self.native.mps._library().magi_moment(
                    z, moment, 1536, threads=(whole * 32,), group_size=(256,)
                )
                inverse = torch.rsqrt(moment + 1e-6)
                self._rotate(product_lib().rotate_normalized, z, inverse, y[offset:end], scale)
            if n > whole:
                part = slice(end, offset + n)
                sizes = [0 for _ in ctx.sizes]
                sizes[i] = n - whole
                y[part].copy_(self.native.stream.rotate(norm(x[part], sizes, fast=True)))
            offset += n
        return y
