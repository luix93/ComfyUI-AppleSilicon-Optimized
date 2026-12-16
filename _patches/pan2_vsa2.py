"""VSA2 sparse attention for PAN2 (FastPan2) on MPS.

FastPan2 is trained with VSA2 (Zhang et al., ICML 2026): a router picks, per head, the tile pairs that get exact
attention, and a gated coarse branch covers the rest. ComfyUI's ``Model Sparse Attention`` node asks
``comfy_kitchen.vsa2_attn_is_available`` before it swaps the block's attention, and that is CUDA-only, so on a Mac
the node leaves every block on dense attention: slower, and not the pattern the weights were trained against.

This module makes the node's VSA2 selection run on MPS. Kitchen's eager ``backends/eager/vsa2_attn.py`` is the
definition and its own functions build the layout, the window and block means, the router's score matmul, the top-k
and the coarse branch, so those follow upstream. Three stages are Metal:

- the router's softmax and its pooling over 16 x 16 window pairs (one pass over the score rows);
- the fine branch, PyTorch's M5 attention kernel walking each query tile's own list of kept key tiles
  (``h3_tile_attention_mps``), writing FP32;
- the merge ``fine + gate * coarse`` with one rounding to the activation dtype, back in input row order.

The result is VSA2 as the reference defines it, with FP32 accumulation, not the dense attention ComfyUI falls back
to on MPS: bytes differ from a run without the node's sparse path. Only graphs that contain the node with ``vsa``
selected on a PAN2 model reach this code. ``ASFP8_PAN2_VSA2=0`` restores ComfyUI's behaviour (dense on MPS).
"""
import functools
import importlib
import os
import struct
from pathlib import Path

import torch

from . import torch_mpp_qcache

TAG = "[AppleSilicon-Optimized/pan2_vsa2]"
ROWS = 128
WINDOWS = 16
_ROUTER_BYTES = 1 << 30     # FP32 score rows held at once

_installed = False
_reference = None           # comfy_kitchen.backends.eager.vsa2_attn
_original_attn = None
_original_available = None
_announced = False
_dead = False               # a Metal stage failed: the node goes back to ComfyUI's dense fallback
calls = 0


class Unavailable(RuntimeError):
    """This device, build or call cannot take the Metal route."""


def _enabled():
    return not _dead and os.environ.get("ASFP8_PAN2_VSA2", "1") != "0"


@functools.lru_cache(maxsize=2)
def _library(dtype):
    source = (Path(__file__).with_suffix(".metal")).read_text()
    return torch.mps.compile_shader(source.replace("DTYPE", dtype))


def _fine_source(dtype):
    """The tile-list kernel with Kitchen's block order (text blocks first) and an FP32 output."""
    from . import h3_tile_attention_mps as tiles
    source = tiles._source(dtype)
    start = source.index("prefill_attention_mpp(")
    prefix, source = source[:start], source[start:]
    edits = (
        ("device T* O [[buffer(3)]],", "device float* O [[buffer(3)]],"),
        ("const bool video_query = query_tile < video_tiles;",
         "const bool video_query = query_tile >= global_tiles;\n"
         "  const int video_query_tile = query_tile - global_tiles;"),
        ("counts[head_idx * video_tiles + query_tile]", "counts[head_idx * video_tiles + video_query_tile]"),
        ("? (selected < count ? indices[(head_idx * video_tiles + query_tile) * width + selected]\n"
         "                            : video_tiles + selected - count)",
         "? (selected < global_tiles ? selected\n"
         "                            : global_tiles + indices[(head_idx * video_tiles + video_query_tile) * width"
         " + selected - global_tiles])"),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise Unavailable("the tile-list attention kernel no longer matches the reviewed source")
        source = source.replace(old, new)
    return prefix + source


@functools.lru_cache(maxsize=2)
def _fine_library(dtype):
    return torch.mps.compile_shader(_fine_source(dtype))


def _metal_dtype(dtype):
    return "bfloat" if dtype == torch.bfloat16 else "half"


def supported(q, k, v, gate):
    """Whether this call can take the Metal route."""
    return (_enabled() and q.device.type == "mps" and q.ndim == 4 and q.shape[-1] == ROWS
            and q.dtype in (torch.bfloat16, torch.float16)
            and k.shape == q.shape and v.shape == q.shape and k.dtype == q.dtype and v.dtype == q.dtype
            and (gate is None or (gate.ndim == 4 and gate.dtype == q.dtype and gate.shape[0] == q.shape[0]
                                  and gate.shape[2:] == q.shape[2:] and gate.shape[1] <= q.shape[1]))
            and not torch.is_grad_enabled()
            and torch_mpp_qcache._hardware() and torch_mpp_qcache._torch_build_supported())


def to_layout(q, k, v, pos, lay):
    """Three ``(T, H, 128)`` inputs at their layout rows of zeroed ``(S, H, 128)`` tensors."""
    src = torch.full((lay.seq,), -1, dtype=torch.int32, device=q.device)
    src[pos] = torch.arange(q.shape[0], dtype=torch.int32, device=q.device)
    out = [torch.empty((lay.seq,) + tuple(q.shape[1:]), dtype=q.dtype, device=q.device) for _ in range(3)]
    _library(_metal_dtype(q.dtype)).to_layout3(q.contiguous(), k.contiguous(), v.contiguous(), src, *out,
                                              q.shape[1] * q.shape[2], threads=out[0].numel(), group_size=256)
    return out


def router_scores(ql, kl, lay, scale):
    """``[H, N_v, N_v]`` FP32 pooled window softmax of every tile pair (``ql``, ``kl``: ``(S, H, 128)``)."""
    qw = _reference.window_means(ql.unsqueeze(0), lay)[0]          # [H, W, 128] fp32
    kw = _reference.window_means(kl.unsqueeze(0), lay)[0]
    heads, windows, _ = qw.shape
    tiles = lay.video_tiles
    live = lay.window_live.to(torch.int32)
    pooled = torch.empty((heads, windows, tiles), dtype=torch.float32, device=ql.device)
    step = max(1, _ROUTER_BYTES // (windows * windows * 4))
    library = _library(_metal_dtype(ql.dtype))
    for a in range(0, heads, step):
        rows = (qw[a:a + step] @ kw[a:a + step].transpose(-1, -2)).contiguous()
        library.router_pool(rows, live, pooled[a:a + step], float(scale), windows,
                            threads=(windows, rows.shape[0]), group_size=(64, 1))
    # dead query windows are zero rows; a tile pair's 16 x 16 window pairs / 256
    return pooled.view(heads, tiles, WINDOWS, tiles).sum(2) / (WINDOWS * WINDOWS)


def key_lists(select):
    """Router selection ``[H, N_v, N_v]`` bool -> each query tile's kept key tiles, ascending, and their count."""
    heads, tiles, _ = select.shape
    counts = select.sum(-1, dtype=torch.int32)
    width = int(counts.max())
    hits = select.nonzero()                                          # rows in (head, query, key) order
    row = hits[:, 0] * tiles + hits[:, 1]
    starts = torch.cumsum(counts.view(-1).long(), 0) - counts.view(-1).long()
    column = torch.arange(hits.shape[0], device=select.device) - starts[row]
    indices = torch.zeros((heads * tiles, width), dtype=torch.int32, device=select.device)
    indices[row, column] = hits[:, 2].to(torch.int32)
    return indices.view(heads, tiles, width), counts


def fine_branch(ql, kl, vl, indices, counts, lay, scale):
    """Exact attention of every layout row over the blocks its block keeps: ``(S, H, 128)`` FP32."""
    rows, heads, dim = ql.shape
    out = torch.empty((rows, heads, dim), dtype=torch.float32, device=ql.device)
    views = [t.transpose(0, 1).unsqueeze(0) for t in (ql, kl, vl)]
    raw = struct.pack("=6i2f12q", 1, heads, dim, rows, rows, 1, float(scale), 1.,
                      *views[0].stride()[:3], *views[1].stride()[:3], *views[2].stride()[:3],
                      rows * heads * dim, dim, heads * dim)
    params = torch.tensor(list(raw), dtype=torch.uint8, device=ql.device)
    sparse = torch.tensor([lay.blocks, lay.video_tiles, indices.shape[-1]], dtype=torch.int32, device=ql.device)
    _fine_library(_metal_dtype(ql.dtype)).custom_attn(
        ql, kl, vl, out, params, sparse, indices.contiguous(), counts.contiguous(), lay.counts.to(torch.int32),
        threads=((rows // 64) * 128, heads, 1), group_size=(128, 1, 1))
    return out


def attention(q, k, v, gate, thw, text_len, topk, scale=None, token_order=None):
    """``comfy_kitchen.vsa2_attn`` on MPS; same arguments and result layout."""
    if _reference is None or not supported(q, k, v, gate):
        raise Unavailable("VSA2 on Metal needs FP16/BF16 (B, T, H, 128) inputs on an M5-or-newer GPU")
    lay = _reference.layout(tuple(int(x) for x in thw), int(text_len), q.device)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    pos = lay.token_pos if token_order is None else lay.token_pos[token_order.long()]
    if pos.shape[0] != q.shape[1]:
        raise Unavailable("token count does not match the layout")
    batch, tokens, heads, dim = q.shape
    out = torch.empty_like(q)
    library = _library(_metal_dtype(q.dtype))
    for b in range(batch):
        ql, kl, vl = to_layout(q[b], k[b], v[b], pos, lay)
        select = _reference.top_pairs(router_scores(ql, kl, lay, scale).unsqueeze(0), topk)[0]
        indices, counts = key_lists(select)
        fine = fine_branch(ql, kl, vl, indices, counts, lay, scale)
        if gate is None:
            coarse, gate_b, gate_rows = fine.new_zeros(1), q.new_zeros(1), 0
        else:
            coarse = _reference.coarse_branch(ql.unsqueeze(0), kl.unsqueeze(0), vl.unsqueeze(0), lay, scale)[0]
            coarse, gate_b, gate_rows = coarse.contiguous(), gate[b].contiguous(), gate.shape[1]
        library.merge_scatter(fine, gate_b, coarse, pos, out[b], heads, lay.blocks, gate_rows,
                              lay.prefix_blocks * ROWS, threads=tokens * heads * dim, group_size=256)
    return out


def _vsa2_attn(q, k, v, gate, thw, text_len, topk, scale=None, token_order=None):
    global _announced, _dead, calls
    if supported(q, k, v, gate):
        try:
            out = attention(q, k, v, gate, thw, text_len, topk, scale, token_order)
        except Unavailable as error:
            print(f"{TAG} Metal VSA2 declined ({error}); using Kitchen's eager definition.")
        except Exception as error:
            # Never take down a render. This call finishes on the eager definition (seconds per call);
            # from the next block on the node sees no VSA2 kernel and keeps dense attention, as stock does.
            _dead = True
            print(f"{TAG} Metal VSA2 failed ({error!r}); disabled for this session, the node falls back to dense.")
        else:
            calls += 1
            if not _announced:
                _announced = True
                print(f"{TAG} VSA2 running on Metal: {q.shape[1]} tokens, {q.shape[2]} heads, "
                      f"each query tile keeps {int(topk)} tiles on average.")
            return out
    return _original_attn(q, k, v, gate, thw, text_len, topk, scale, token_order)


def _is_available(device=None):
    if _original_available(device):
        return True
    return (_enabled() and device is not None and torch.device(device).type == "mps"
            and torch_mpp_qcache._hardware() and torch_mpp_qcache._torch_build_supported())


def install():
    global _installed, _reference, _original_attn, _original_available
    if _installed or os.environ.get("ASFP8_PAN2_VSA2", "1") == "0":
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    try:
        import comfy_kitchen as ck
        reference = importlib.import_module("comfy_kitchen.backends.eager.vsa2_attn")
    except Exception:
        return
    needed = ("layout", "window_means", "top_pairs", "coarse_branch")
    if not all(hasattr(ck, name) for name in ("vsa2_attn", "vsa2_attn_is_available")) \
            or not all(hasattr(reference, name) for name in needed) \
            or (reference.ROWS, reference.WINDOWS_PER_TILE) != (ROWS, WINDOWS):
        return
    if not (torch_mpp_qcache._hardware() and torch_mpp_qcache._torch_build_supported()):
        return
    _reference = reference
    _original_attn, _original_available = ck.vsa2_attn, ck.vsa2_attn_is_available
    ck.vsa2_attn, ck.vsa2_attn_is_available = _vsa2_attn, _is_available
    _installed = True
    print(f"{TAG} FastPan2's VSA2 sparse attention (Model Sparse Attention node, method vsa) runs on Metal: "
          "router pooling, fine attention over the kept tiles and the gated coarse merge. "
          "ASFP8_PAN2_VSA2=0 keeps ComfyUI's dense fallback.")
