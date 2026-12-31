"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import magi2 as m
from .grouped import (
    can_use_int8_grouped_mm,
    can_use_triton_swiglu,
    grouped_mm,
    grouped_mm_int8,
    prepare_groups,
    swiglu7,
    swiglu7_rotate,
)
from .magi2_config import load_config
from .weights import (
    BankReader,
    HostCache,
    Matrix,
    PinnedStaging,
    ShardWarmer,
    Swap,
    _EVICT_RESERVE_BYTES,
    _GIB,
    _readahead_capacity,
    supports_readahead,
    readahead_workers,
    _cuda_headroom,
    inspect_checkpoint,
    rotate,
    uncached_file_ranges,
    unpack,
)

_HIGH_VRAM_INT8_HEADROOM = 10 * _GIB


def config():
    return load_config(str(Path(__file__).with_name("magi2.json")))


def chunks(sizes, step, prepare=None):
    """Contiguous token intervals with their modality and corresponding RMSNorm sizes."""
    start = 0
    partitions = getattr(prepare, "partitions", None)
    for i, size in enumerate(sizes):
        parts = partitions(size, step) if partitions is not None else step
        if isinstance(parts, int):
            parts = (min(size - off, step) for off in range(0, size, step))
        for n in parts:
            yield slice(start, start + n), i, [n if j == i else 0 for j in range(len(sizes))]
            start += n


def _projection_parts(rows, step, prepare):
    # Some MPS providers can batch full projections while preserving a short
    # last chunk's original matmul and reduction order.
    partitions = getattr(prepare, "partitions", None)
    return partitions(len(rows), step) if partitions is not None else step


def _projection(x, weight, *, out=None):
    """Run one bounded dense block. Only explicit MPS options supply a custom product."""
    if not isinstance(weight, torch.Tensor):
        return weight(x, out=out)
    if out is not None:
        return torch.mm(x, weight.T, out=out)
    return F.linear(x, weight)


class Projector(torch.nn.Module):
    def __init__(self, source, matrix):
        super().__init__()
        self.matrix = matrix
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def weight_for(self, kind, device, prepare=None):
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        if prepare is not None and device.type == "mps":
            result = prepare(self.matrix, i*d, (i+1)*d, device)
            if result is not None:
                return result
        return self.matrix.materialize(i*d, (i+1)*d, device)

    def forward(self, x, step, *, rotated=False, prepare=None):
        # Split/merge projections have one weight across all modalities.
        weight = self.weight_for(0, x.device, prepare)
        out = x.new_empty(len(x), self.out_features)
        need_rotate = self.matrix.rotated and not rotated
        step = _projection_parts(x, step, prepare)
        for src, dst in zip(x.split(step), out.split(step)):
            _projection(rotate(src) if need_rotate else src, weight, out=dst)
        return out


def _load(handle, module, prefix, device, cache=None):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = Matrix(handle, prefix + name + ".weight", old.weight.shape, cache)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            setattr(obj, "source_" + attr, Matrix(handle, prefix + name, param.shape, cache))
            delattr(obj, attr)
            continue
        v = (cache.get(handle, prefix + name) if cache and torch.device(device).type == "mps"
             else handle.get_tensor(prefix + name))
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        # Only used while preparing a step. Keep the 480 MiB text projection
        # on its CPU mapping across the 40 transformer layers.
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options, add_to=None, *, rotated=False):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    need_rotate = g.rotated and not rotated
    fuse_rot = p.fmt == "int8_tensorwise" and p.rotated and options.fast_grouped_mm
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        prepare = options.mps_linear if len(rows) >= 512 else None
        left = gate_up.weight_for(i, x.device, prepare)
        right = down.weight_for(i, x.device, prepare)
        step = (options.mps_projection_rows or options.token_chunk) if prepare else options.token_chunk
        step = _projection_parts(rows, step, prepare)
        for a, b in zip(rows.split(step), dst.split(step)):
            pair = _projection(rotate(a) if need_rotate else a, left)
            activation = getattr(prepare, "activate", None) if p.rotated and p.fmt == "convrot_w4a4" else None
            projected = activation(pair) if activation is not None else None
            if projected is not None:
                del pair
            elif fuse_rot:
                projected = swiglu7_rotate(pair, fast=True)
                del pair
            else:
                h = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                projected = rotate(h) if p.rotated else h
                del h
            if add_to is None:
                _projection(projected, right, out=b)
            else:
                b.add_(_projection(projected, right))
            del projected
        del left, right
    return result


def _experts(moe, x, options, interrupt, staging=None):
    """Route experts and stream paired gate/up and down tiles.

    Preserves the bounded one-head-at-a-time path for non-INT8 formats and
    low-VRAM devices. Uses continuous cross-head pipelining for INT8 only when
    ample VRAM headroom is available.
    """
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    out = torch.empty_like(src)
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    high_vram_int8 = (
        gate.fmt == "int8_tensorwise" and down.fmt == "int8_tensorwise"
        and options.fast_grouped_mm and x.is_cuda
        and _cuda_headroom(x.device) >= max(_HIGH_VRAM_INT8_HEADROOM, rows * 96 * 1024 + 2 * _GIB)
    )
    with BankReader(gate, down, x.device, prefetch, staging=staging) as reader:
        if high_vram_int8:
            return _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias)
        return _heads(moe, options, interrupt, reader, src, out, routing, bias)


def _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                      options, limit, acc, *, gather=False):
    idx = tokens[begin:end]
    fuse_gate = (gate.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, gs))
    fuse_down = (down.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, ds))
    fuse_rot = down.fmt == "int8_tensorwise" and down.rotated and options.fast_grouped_mm
    project = project_glu = indexed_pair = None
    if (options.mps_experts is not None and options.fast_grouped_mm and head.device.type == "mps"
            and gate.fmt == down.fmt == "convrot_w4a4" and head.dtype == torch.bfloat16):
        prepare, project = options.mps_experts[:2]
        if len(options.mps_experts) >= 3 and down.rotated:
            project_glu = options.mps_experts[2]
            if (len(options.mps_experts) == 4 and gather and gate.rotated and head.shape[1] == 512
                    and head.is_contiguous() and tokens.dtype == torch.int64 and tokens.is_contiguous()):
                indexed_pair = options.mps_experts[3]
            # Fused down activation does not need BF16 intermediate and
            # rotation buffers. Amortize the grouped tail over more rows.
            if limit >= 16384:
                # Direct indexed input and output avoid the repeated BF16
                # gather and second result copy. Bound the largest pair at 512 MiB.
                limit = max(limit, 65536 if indexed_pair is not None else 32768)
        wg, wd = prepare(*gs), prepare(*ds)
    else:
        wg = None if fuse_gate else unpack(gate.fmt, gs)
        wd = None if fuse_down else unpack(down.fmt, ds)
    for offset in range(0, len(idx), limit):
        take = idx[offset:offset+limit]
        size = lengths
        if len(idx) > limit:
            size, cursor = [], 0
            for n in lengths:
                size.append(max(0, min(cursor+n, offset+limit) - max(cursor, offset)))
                cursor += n
        groups = prepare_groups(size)
        if indexed_pair is not None:
            indexed_pair(head, take, wg, wd, groups, acc[begin+offset:begin+offset+len(take)])
            continue
        inp = head.index_select(0, take)
        if project is not None:
            pair = project(inp, wg, groups)
        elif fuse_gate:
            pair = grouped_mm_int8(inp, gs[0], gs[1], groups, fast=True)
        else:
            pair = grouped_mm(inp, wg, groups, fast=options.fast_grouped_mm)
        del inp
        if project_glu is not None and pair.shape[-1] == 4096:
            y = project_glu(pair, wd, groups)
            del pair
        else:
            if fuse_rot:
                args = swiglu7_rotate(pair, fast=True)
                del pair
            else:
                hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                args = rotate(hidden) if down.rotated else hidden
                del hidden
            if project is not None:
                y = project(args, wd, groups)
            elif fuse_down:
                y = grouped_mm_int8(args, ds[0], ds[1], groups, fast=True)
            else:
                y = grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
            del args
        if gather:
            acc[begin+offset:begin+offset+len(take)].copy_(y)
        else:
            scale = weights[begin+offset:begin+offset+len(take)]
            acc.index_add_(0, take, y.float().mul_(scale[:, None]))
        del y
    del wg, wd


def _heads(moe, options, interrupt, reader, src, out, routing, bias):
    """Low-VRAM one-head-at-a-time streaming path (exact default for non-INT8 and tight VRAM caps)."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    limit = max(2048, options.token_chunk * 8)
    gather = (src.device.type == "mps" and src.dtype == torch.bfloat16 and options.fast_grouped_mm
              and moe.top_k == 8 and d % 4 == 0 and 0 < rows * d * 8 <= 2**29
              and hasattr(torch.mps, "compile_shader"))
    maps = None
    if gather and (H, E, d) == (16, 256, 512) and rows <= 65536 and options.token_chunk >= 2048:
        from .mps import route_heads
        router = getattr(options.mps_linear, "route_heads", route_heads)
        maps = router(src, routing, bias, moe.route_scale)
    for h in range(H):
        interrupt()
        head = src[:, h]
        if maps is not None:
            tokens, weights, order, counts = maps[h]
        else:
            scores = torch.sigmoid(F.linear(head.float(), routing[h]))
            ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
            weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
            flat = ids.flatten()
            order = flat.argsort(stable=True)
            counts = torch.bincount(flat, minlength=E).tolist()
            tokens, weights = order // moe.top_k, weights.flatten()[order]
            del scores, flat, ids
        if gate.rotated:
            head = getattr(options.mps_linear, "rotate_head", rotate)(head)
        acc = (src.new_empty(rows * 8, d) if gather else
               torch.zeros(rows, d, device=src.device, dtype=torch.float32))
        spans = [(h*E+i, h*E+min(E, i+batch)) for i in range(0, E, batch) if any(counts[i:i+batch])]
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of GPU staging buffers.
        events = []
        for (lo, hi), (gs, ds) in zip(spans, reader.batches(spans)):
            lengths = counts[lo-h*E:hi-h*E]
            end = begin + sum(lengths)
            if len(events) >= 2:
                events.pop(0).synchronize()
            _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                              options, limit, acc, gather=gather)
            if reader.pool is not None:
                events.append(torch.cuda.current_stream(src.device).record_event())
            del gs, ds
            begin = end
        if gather:
            from .mps import reduce_experts
            reduce = getattr(options.mps_linear, "reduce_head", None)
            if reduce is None or not reduce(acc, weights, order, out[:, h]):
                out[:, h].copy_(reduce_experts(acc, weights, order))
        else:
            out[:, h].copy_(acc)
        del acc, head, order
    return out.flatten(1)


def _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias):
    """High-VRAM INT8 path: upfront all-head routing, in-place rotation, and cross-head pipelining."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    tokens_by_head, weights_by_head, count_rows = [], [], []
    for h in range(H):
        interrupt()
        scores = torch.sigmoid(F.linear(src[:, h].float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        w = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.argsort(stable=True)
        count_rows.append(torch.bincount(flat, minlength=E))
        tokens_by_head.append((order // moe.top_k).to(torch.int32))
        weights_by_head.append(w.flatten()[order])
        del scores, flat, ids, order, w
    counts_all = torch.stack(count_rows).tolist()
    del count_rows

    # Rotate src in place in bounded chunks so we never allocate a second full [rows, H, d] tensor.
    if gate.rotated:
        for chunk in src.split(options.token_chunk):
            chunk.copy_(rotate(chunk))

    schedule = []
    for h in range(H):
        counts = counts_all[h]
        begin = 0
        had_any = False
        for i in range(0, E, batch):
            lengths = counts[i:i+batch]
            total = sum(lengths)
            if total:
                schedule.append((h, h*E + i, h*E + min(E, i+batch), lengths, begin, begin + total))
                begin += total
                had_any = True
        if not had_any:
            out[:, h].zero_()

    triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
    limit = min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8)))

    raw_spans = [(lo, hi) for _, lo, hi, _, _, _ in schedule]
    cur_h = -1
    acc = head = tokens = weights = None
    events = []
    for (h, lo, hi, lengths, begin, end), (gs, ds) in zip(schedule, reader.batches(raw_spans)):
        if h != cur_h:
            if cur_h >= 0:
                out[:, cur_h].copy_(acc)
                del acc
                tokens_by_head[cur_h] = weights_by_head[cur_h] = None
            interrupt()
            cur_h = h
            head = src[:, h]
            tokens = tokens_by_head[h]
            weights = weights_by_head[h]
            acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        if len(events) >= 2:
            events.pop(0).synchronize()
        _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                          options, limit, acc)
        if reader.pool is not None:
            events.append(torch.cuda.current_stream(src.device).record_event())
        del gs, ds
    if cur_h >= 0:
        out[:, cur_h].copy_(acc)
        del acc
    return out.flatten(1)


def _mlp(module, x, ctx, options, interrupt, staging=None):
    dense = isinstance(module, m.MLP)
    pre_rotated = not dense and all(
        (p.matrix.fmt == "int8_tensorwise" or (x.device.type == "mps" and options.fast_grouped_mm
                and p.matrix.fmt == "convrot_w4a4")) and p.matrix.rotated
        for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
    )
    combine = getattr(options.mps_linear, "normalized_mlp", None) if pre_rotated else None
    prepared = combine(module, x, ctx) if combine is not None else None
    if prepared is not None:
        x = prepared
    else:
        for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
            x[sl].copy_(module.pre_norm(x[sl], sizes, fast=options.fast_grouped_mm))
        if dense:
            return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
        if pre_rotated:
            for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                x[sl].copy_(rotate(x[sl]))
    split = options.mps_linear if getattr(options.mps_linear, "prepare_split", False) else None
    step = (options.mps_projection_rows or options.token_chunk) if split else options.token_chunk
    expanded = (module.split_linear(x, step, rotated=pre_rotated, prepare=split) if split else
                module.split_linear(x, step, rotated=pre_rotated))
    routed = _experts(module.moe_mlp, expanded, options, interrupt, staging=staging)
    del expanded
    routed = module.merge_linear(routed, options.mps_projection_rows or options.token_chunk,
                                 prepare=options.mps_linear)
    shared = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
                  rotated=pre_rotated)
    _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
         add_to=shared, rotated=pre_rotated)
    return routed.add_(shared)


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    in_order = (x.device.type == "mps" and options.fast_grouped_mm
                and getattr(ctx, "identity_order", False))
    fuse_qk = (in_order and (H, G, D) == (64, 8, 128)
               and a.q_norm.eps == a.k_norm.eps == 1e-6 and rope.shape[-1] in (96, 128))
    if fuse_qk:
        from .mps import qk_rope
    gates = x.new_empty((len(x), H), dtype=torch.float32)
    q = x.new_empty((len(x), H, D))
    k = x.new_empty((len(x), G, D))
    v = torch.empty_like(k)
    # Construct Q/K/V directly in sequence order. Holding a second copy of
    # every token's unnormalized QKV is expensive at 720p.
    active = -1
    step = options.mps_projection_rows or options.token_chunk
    for sl, kind, sizes in chunks(ctx.sizes, step, options.mps_linear):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = a.linear_qkv.weight_for(idx, x.device, options.mps_linear if idx == 0 else None)
            active = idx
        rows = a.pre_norm(x[sl], sizes, fast=options.fast_grouped_mm)
        # MPS selects a different FP32 reduction for a short final GEMM.
        # Preserve the original gate batches even for wide INT8 products.
        gate = getattr(options.mps_linear, "attention_gate", None)
        if gate is not None and gate(a, rows, sizes, gates[sl]):
            pass
        elif step > options.token_chunk and len(rows) > options.token_chunk:
            for sub, _, parts in chunks(sizes, options.token_chunk):
                gates[sl][sub].copy_(a.linear_g(rows[sub].float(), parts).sigmoid_())
        else:
            gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        raw = _projection(rotate(rows) if a.linear_qkv.matrix.rotated else rows, w)
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = sl if in_order else ctx.perm[sl]
        coord = rope[pos]
        fused = False
        if fuse_qk:
            qs = a.q_norm.weight.view(-1, D)[kind if a.q_norm.num_modality > 1 else 0]
            ks = a.k_norm.weight.view(-1, D)[kind if a.k_norm.num_modality > 1 else 0]
            fused = qk_rope(raw, qs, ks, coord, q[sl], k[sl])
        if not fused:
            q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord)
            k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
    del qr, kr, vr, raw, w, rows
    if options.mps_attention is not None and x.device.type == "mps":
        attended = m.attention_with_sinks(q, k, v, a.sinks, ctx.valid, mps_attention=options.mps_attention)
    else:
        attended = m.attention_with_sinks(q, k, v, a.sinks, ctx.valid)
    del q, k, v
    # x is scratch owned by this branch. Reuse it for the output projection.
    active = -1
    for sl, kind, _ in chunks(ctx.sizes, step, options.mps_linear):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = a.linear_proj.weight_for(idx, x.device, options.mps_linear if idx == 0 else None)
            active = idx
        pos = sl if in_order else ctx.perm[sl]
        part = None
        if in_order and a.linear_proj.matrix.rotated:
            gate_output = getattr(options.mps_linear, "gate_output", None)
            if gate_output is not None:
                part = gate_output(attended[pos], gates[sl])
                if part is not None:
                    _projection(part, w, out=x[sl])
                    continue
        if in_order:
            from .mps import apply_attention_gate
            part = apply_attention_gate(attended[pos], gates[sl])
        if part is None:
            part = attended[pos].float().mul_(gates[sl, :, None]).flatten(1).bfloat16()
        _projection(rotate(part) if a.linear_proj.matrix.rotated else part, w, out=x[sl])
    return x


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None,
              *, staging=None):
    """Update a contiguous, modality-sorted hidden state in place."""
    if hidden.device.type == "mps" and hasattr(options.mps_attention, "for_grid"):
        # A cached model can render several resolutions. Bind the independent
        # clip context to this layer only. Never change the loader's Swap.
        provider = options.mps_attention.for_grid(
            getattr(ctx, "clip_grid", None), ctx.sizes, ctx.valid, ctx.identity_order, i)
        options = replace(options, mps_attention=provider)
    with safe_open(path, framework="pt", device="cpu") as f:
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        _load(f, layer, f"block.layers.{i}.", hidden.device, cache)
        s = hidden.view(len(hidden), layer.n, -1)
        # Normalize the tiny 4x4 residual matrices together. Keep the much
        # larger stream projections in their original bounded chunks.
        batch_residual = hidden.device.type == "mps" and options.fast_grouped_mm and layer.n == 4
        if batch_residual:
            from .mps import finish_residual, sinkhorn4
        # A local, opt-in projection provider can preserve the original 2048-row
        # FP32 reductions while keeping their normalized input in GPU registers.
        plan = getattr(options.mps_linear, "layer_plan", None) if batch_residual else None
        native = plan(ctx, options, hidden, i) if plan is not None else None
        if native is not None:
            options = replace(options, mps_projection_rows=native.projection_rows, mps_linear=native)
        for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
            interrupt()
            x = hidden.new_empty((len(s), cfg.hidden_size))
            post = hidden.new_empty(len(s), layer.n)
            res = hidden.new_empty((len(s), layer.n, layer.n),
                                   dtype=torch.float32 if batch_residual else hidden.dtype)
            prepared = native is not None and native.residual_input(branch, s, ctx, post, res, x)
            if not prepared:
                for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
                    post[sl], res[sl], x[sl] = branch.pre(s[sl], SimpleNamespace(sizes=sizes), defer=batch_residual)
            if batch_residual:
                normalized = sinkhorn4(res, branch.SINKHORN_ITERS, branch.EPS)
                res = (normalized if normalized is not None else branch.normalize_residual(res)).to(hidden.dtype)
                del normalized
            out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                   else _mlp(layer.mlp, x, ctx, options, interrupt, staging=staging))
            del x
            if not prepared or not finish_residual(s, out, post, res):
                for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                    if not batch_residual or not finish_residual(s[sl], out[sl], post[sl], res[sl]):
                        s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
            del out, res, post
    return hidden


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None, *, files=None):
        self.cfg = cfg or config().arch_config
        self.cache = (HostCache(options.ram_cache_gb, options.vram_cache_gb, device)
                      if options.ram_cache_gb or options.vram_cache_gb else None)
        # A model loader can pass inspect_checkpoint's ordered result directly.
        self.files = inspect_checkpoint(root, self.cfg.num_layers) if files is None else list(files)
        if len(self.files) != self.cfg.num_layers + 1:
            raise ValueError(f"Expected MAGI-2 adapters and {self.cfg.num_layers} layer shards")
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        self._device = torch.device(device)
        self._staging = PinnedStaging() if (options.prefetch and self._device.type == "cuda") else None
        self._disk_plan = None
        self._metal_pressure = None
        self.clip_reuse = None
        self.clip_grid = None
        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    def close(self):
        self.clip_reuse = None
        self.clip_grid = None
        if self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _run_layers(self, hidden, rope, ctx):
        layer_files = self.files[1:]
        metal = hidden.device.type == "mps"
        if metal and self.options.prefetch:
            from .metal_stream import MetalStream, PressureMonitor
            if self._disk_plan is None:
                self._disk_plan = MetalStream.create(layer_files, self.cache)
            if isinstance(self._disk_plan, MetalStream):
                # Track pressure across all steps in this clip, independently
                # of the loader cache that may survive between prompts.
                if self._metal_pressure is None:
                    self._metal_pressure = PressureMonitor()
                state = self.clip_reuse
                start = 0
                if state is not None:
                    banks = self._disk_plan.banks
                    if len(banks) != 40 or any(banks[:2] + banks[38:]) or not all(banks[2:38]):
                        raise ValueError("Metal residual reuse requires the full MAGI-2 INT4 layer layout")
                    if state.start():
                        # Decide before the reader submits any bulk I/O. Both
                        # leading layers and both tail layers are dense.
                        for i in range(2):
                            self.interrupt()
                            run_layer(layer_files[i], i, hidden, rope, ctx, self.cfg, self.options,
                                      self.interrupt, self.cache, staging=self._staging)
                            self.on_layer()
                        start = 2
                        if state.apply(hidden, ctx.sizes):
                            self.on_layer(36)
                            start = 38
                short_clip = len(hidden) <= 20000 and self.options.mps_experts is not None
                iterator = self._disk_plan.layers(self.cache, self.interrupt, pressure=self._metal_pressure,
                                                  start_layer=start, short_clip=short_clip)
                with closing(iterator) as layers:
                    for i, file, cache in layers:
                        if state is not None and i == 2:
                            state.capture(hidden, ctx.sizes)
                        if state is not None and i == 38 and start != 38:
                            state.finish(hidden)
                        run_layer(file, i, hidden, rope, ctx, self.cfg, self.options,
                                  self.interrupt, cache, staging=self._staging)
                        self.on_layer()
                return
        if metal and self.clip_reuse is not None:
            raise RuntimeError("Enable MAGI-2 prefetch with a suitable Metal cache to allow residual reuse.")
        warm_enabled = self.options.prefetch and (metal or (hidden.is_cuda and supports_readahead()))
        workers = (4 if metal else readahead_workers(hidden.device, self.cache)) if warm_enabled else 1
        if self._disk_plan is None:
            step_ranges = [uncached_file_ranges(f) for f in layer_files] if warm_enabled else [[] for _ in layer_files]
            step_bytes = [sum(b - a for a, b in r) for r in step_ranges]
            total_bytes = sum(step_bytes)
            evict_uncached = bool(warm_enabled and total_bytes
                                  and total_bytes > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
            with ShardWarmer(warm_enabled and bool(total_bytes), workers=workers) as warmer:
                for i, file in enumerate(layer_files):
                    if i + 1 < len(layer_files) and step_ranges[i + 1]:
                        warmer.schedule(layer_files[i + 1], step_ranges[i + 1], current_bytes=step_bytes[i])
                    run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                              self.cache, staging=self._staging)
                    # Avoid evicting an uncached tail if there is room for it.
                    fully_cached = (warm_enabled and not evict_uncached and self.cache is not None
                                    and not uncached_file_ranges(file, self.cache.tensors))
                    warmer.finish_layer(file, evict=evict_uncached or fully_cached)
                    self.on_layer()
            if self.cache:
                self.cache.frozen = True
            cached_keys = set(self.cache.tensors) if self.cache else None
            self._disk_plan = [
                (r, sum(b - a for a, b in r))
                for r in (uncached_file_ranges(f, cached_keys) for f in layer_files)
            ]
            return

        disk_indices = [i for i, (r, _) in enumerate(self._disk_plan) if r]
        total_disk = sum(b for _, b in self._disk_plan)
        evict_uncached = bool(warm_enabled and total_disk
                              and total_disk > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
        with ShardWarmer(warm_enabled and bool(disk_indices), workers=workers) as warmer:
            # Start warming the first uncached shard while cached layers execute.
            if disk_indices:
                u0 = disk_indices[0]
                warmer.schedule(layer_files[u0], self._disk_plan[u0][0], current_bytes=0)
            pos = 0
            for i, file in enumerate(layer_files):
                is_disk = pos < len(disk_indices) and disk_indices[pos] == i
                if is_disk and pos + 1 < len(disk_indices):
                    u_next = disk_indices[pos + 1]
                    warmer.schedule(layer_files[u_next], self._disk_plan[u_next][0],
                                    current_bytes=self._disk_plan[i][1])
                run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                          self.cache, staging=self._staging)
                if is_disk:
                    warmer.finish_layer(file, evict=evict_uncached)
                    pos += 1
                self.on_layer()

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        ctx = m.ForwardContext(modality, valid)
        ctx.clip_grid = getattr(self, "clip_grid", None)
        rope = self.pre.rope(coords)
        size = self.options.token_chunk
        hidden = x.new_empty(len(x), self.pre.width, dtype=torch.bfloat16)
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            n = sizes[m.TEXT]
            # Each token interval has one modality. Avoid nonzero() and
            # device synchronizations for the two empty modalities.
            if kind == m.TEXT:
                emb = self.pre.text_embedder
                hidden[sl] = F.linear(text[p:p+n].float(), emb.weight.to(x.device), emb.bias.to(x.device))
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                hidden[sl] = emb(x[idx, :emb.in_features].float())
            hidden[sl, :time_features.shape[1]] = time_features[idx]
            p += n
        self._run_layers(hidden, rope, ctx)
        out = x.new_zeros(len(x), self.post.out_dim)
        for sl, kind, _ in chunks(ctx.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden[sl], None, [], 1e-6, torch.float32, fast=self.options.fast_grouped_mm)
            out[ctx.perm[sl], :linear.out_features] = linear(normed).to(out.dtype)
        return out
