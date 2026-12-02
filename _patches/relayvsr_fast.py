"""RelayVSR (ComfyUI nightly fca60fe7+) on MPS.

Keyframe DiT: RelayVSR's INT8 ConvRot checkpoints run faster through ComfyUI's
own W8A16 path than through the pack's W8A8 INT8 kernel (fp16 activations,
one sampling step): measured ×2 6.6 -> 5.4 s and ×4 33.8 -> 29.0 s on the
294-frame test clip, with stock's bytes. While the DiT runs, the INT8 route
stands down (int8_linear_kernel_mps.stand_down). ASFP8_RELAYVSR_INT8=1 keeps
the W8A8 route.

Window attention: Kitchen's eager window_attention (the only backend on MPS)
walks query tiles in Python, slicing key crops, rebuilding the same boolean
mask and running one masked SDPA per tile. _window_attention keeps Kitchen's
tiles, key order and SDPA kernel, but caches the gather indices and masks per
geometry and runs every same-shaped tile of a call as one batched SDPA (each
batch row is an independent kernel instance, so the bytes are unchanged).
ASFP8_RELAYVSR_WINDOW=0 restores Kitchen's loop.

On M5+ the tiles run PyTorch's own MPP prefill kernel (compiled from the
installed, hash-checked headers) with two changes: the boolean mask is read
bit-packed (one word per row and 32-key block, ASFP8_RELAYVSR_BITMASK=0 reads
bytes), and key blocks the mask hides are skipped, which leaves the
online-softmax state bit-identical (per simdgroup at head dim 64, per
threadgroup at 128 for the DiT). ASFP8_RELAYVSR_MPP=0 keeps native SDPA.

Measured on a 294-frame 864x480 clip: x2 48.3 -> 25.4 s, x4 227.3 -> 91.2 s,
latent and frames byte-identical to stock.

Kill switch: ASFP8_RELAYVSR_FAST=0.
"""
import functools
import math
import os
import struct
import types

import torch

TAG = "[AppleSilicon-Optimized/relayvsr]"
_installed = False


_geometry = {}
_calls = 0
_mpp_calls = 0
_mpp_libraries = {}
_mpp_dead = False


def _mpp_available(q):
    from . import torch_mpp_qcache as mpp
    return (not _mpp_dead and os.environ.get("ASFP8_RELAYVSR_MPP", "1") == "1"
            and os.environ.get("ASFP8_RELAYVSR_BITMASK", "1") == "1"
            and q.shape[-1] in (64, 128) and q.dtype in (torch.float16, torch.bfloat16)
            and mpp._hardware() and mpp._torch_build_supported()
            and os.environ.get("PYTORCH_MPS_FAST_MATH", "0") == "0")


@functools.lru_cache(maxsize=256)
def _mpp_params(shape, keys, kv_heads, qs, ks, vs, os_, ms):
    n, heads, q_len, dim = shape
    # sdp::calculate_scale: 1 / sqrt(D) in double, stored as float
    raw = struct.pack("=6i2f12q", n, heads, dim, q_len, keys, heads // kv_heads,
                      1.0 / math.sqrt(dim), 1.0, *qs, *ks, *vs, *os_)
    return (torch.tensor(list(raw), dtype=torch.uint8, device="mps"),
            torch.tensor(list(struct.pack("=4q", *ms)), dtype=torch.uint8, device="mps"))


def _masked_mpp(qt, kt, vt, mask, scale, table=None):
    """PyTorch's MPP prefill attention (bool mask) with fully masked key blocks
    skipped, or None. qt [N,H,L,D], kt/vt [N,Hkv,S,D], mask [N,1,L,S] bool."""
    global _mpp_dead, _mpp_calls
    from . import torch_mpp_qcache as mpp
    n, heads, q_len, dim = qt.shape
    if (_mpp_dead or os.environ.get("ASFP8_RELAYVSR_MPP", "1") != "1" or dim not in (64, 128)
            or (dim == 128 and table is None)
            or qt.dtype not in (torch.float16, torch.bfloat16) or scale is not None
            or not mpp._hardware() or not mpp._torch_build_supported()
            or os.environ.get("PYTORCH_MPS_FAST_MATH", "0") != "0"
            or os.environ.get("PYTORCH_MPS_DISABLE_PREFILL_ATTENTION", "0") not in ("", "0")
            or q_len <= 8 or mask.dtype != torch.bool or mask.stride(-1) != 1
            or any(t.stride(-1) != 1 for t in (qt, kt, vt)) or heads % kt.shape[1]):
        return None
    try:
        name = "half" if qt.dtype == torch.float16 else "bfloat"
        window = table is not None
        lib = _mpp_libraries.get((name, window, dim))
        if lib is None:
            lib = _mpp_libraries[(name, window, dim)] = torch.mps.compile_shader(
                mpp._source(name, head_dim=dim, cache_query=False, skip_masked=True, window_geometry=window))
        keys = kt.shape[2]
        out = torch.empty(qt.shape, device=qt.device, dtype=qt.dtype)
        if window:
            # byte offset of each tile's [nq, W] words; W words per row
            m, mstride = table, (table.shape[1] * table.shape[2] * 4, 0, table.shape[2], 1)
        else:
            m = mask.expand(n, heads, q_len, keys)
            mstride = m.stride()
        params, mparams = _mpp_params(tuple(qt.shape), keys, kt.shape[1], qt.stride()[:3], kt.stride()[:3],
                                      vt.stride()[:3], out.stride()[:3], tuple(mstride))
        lib.masked_attn(qt, kt, vt, out, params, mparams, m,
                        threads=(((q_len + 63) // 64) * 128, heads, n), group_size=(128, 1, 1))
        _mpp_calls += 1
        return out
    except Exception as exc:
        _mpp_dead = True
        print(f"{TAG} masked MPP attention unavailable, keeping SDPA ({exc!r})")
        return None


def _plan(q_shape, k_shape, kh, kw, temporal_window, clamp, device):
    """Kitchen's tiling, as gather indices and masks grouped by tile shape."""
    from comfy_kitchen.backends.eager import na
    batch, tq, h, w, nh, hd = q_shape
    tk = k_shape[1]
    windows = list(zip(kh, kw)) if len(kh) > 1 else [(kh[0], kw[0])] * tk
    if clamp:
        windows = [(min(wh, h), min(ww, w)) for wh, ww in windows]
    planes_per_query = min(temporal_window, tk)
    tile_h, tile_w = na._pick_tiles((h, w), (max(a for a, _ in windows), max(b for _, b in windows)),
                                    na.NA_SCORE_BUDGET // planes_per_query)
    axes = {}

    def axis(q0, q1, size, window):
        key = (q0, size, window)
        if key not in axes:
            axes[key] = na._axis_keys(q0, q1, size, window, clamp, device)
        return axes[key]

    groups = {}
    for t in range(tq):
        last = t + tk - tq
        planes = range(max(0, last - temporal_window + 1), last + 1)
        for y0 in range(0, h, tile_h):
            y1 = min(y0 + tile_h, h)
            for x0 in range(0, w, tile_w):
                x1 = min(x0 + tile_w, w)
                kidx, masks = [], []
                geo = [y0, x0, x1 - x0, len(planes)]
                for p in planes:
                    top, bottom, rows = axis(y0, y1, h, windows[p][0])
                    left, right, cols = axis(x0, x1, w, windows[p][1])
                    geo += [sum(k.numel() for k in kidx), top, left, right - left,
                            windows[p][0] // 2, windows[p][0], windows[p][1] // 2, windows[p][1]]
                    yy = torch.arange(top, bottom, device=device)[:, None]
                    xx = torch.arange(left, right, device=device)[None, :]
                    kidx.append(((p * h + yy) * w + xx).reshape(-1))
                    masks.append((rows[:, None, :, None] & cols[None, :, None, :]).flatten(2).flatten(0, 1))
                yy = torch.arange(y0, y1, device=device)[:, None]
                xx = torch.arange(x0, x1, device=device)[None, :]
                qidx = ((t * h + yy) * w + xx).reshape(-1)
                kidx = torch.cat(kidx)
                geo += [0] * (36 - len(geo))
                groups.setdefault((qidx.numel(), kidx.numel()), []).append(
                    (qidx, kidx, torch.cat(masks, dim=-1), geo))
    plan = []
    for (nq, nk), tiles in groups.items():
        # The window table reproduces Kitchen's mask only for its unclamped
        # windows over at most 4 planes; otherwise only the mask is used.
        table = None
        if os.environ.get("ASFP8_RELAYVSR_BITMASK", "1") == "1":
            m = torch.stack([t[2] for t in tiles])                  # [T, nq, nk] bool
            pad = (-nk) % 32
            m = torch.nn.functional.pad(m, (0, pad)).view(len(tiles), nq, -1, 32).to(torch.int64)
            words = (m << torch.arange(32, device=device)).sum(-1)    # exact: disjoint bits
            table = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous()
        plan.append((torch.stack([t[0] for t in tiles]), torch.stack([t[1] for t in tiles]),
                     torch.stack([t[2] for t in tiles]).unsqueeze(1), table))
    return plan


def _window_attention_eager(q, k, v, kh, kw, temporal_window, clamp, scale=None):
    """Byte-identical to comfy_kitchen.backends.eager.na.window_attention."""
    global _calls
    batch, tq, h, w, nh, hd = q.shape
    tk, kv_heads = k.shape[1], k.shape[4]
    key = (tuple(q.shape), tuple(k.shape), tuple(kh), tuple(kw), temporal_window, clamp, str(q.device))
    plan = _geometry.get(key)
    if plan is None:
        if len(_geometry) > 8:
            _geometry.clear()
        plan = _geometry[key] = _plan(q.shape, k.shape, kh, kw, temporal_window, clamp, q.device)
    gqa = {"enable_gqa": True} if nh != kv_heads else {}
    qf = q.reshape(batch, tq * h * w, nh, hd)
    kf = k.reshape(batch, tk * h * w, kv_heads, hd)
    vf = v.reshape(batch, tk * h * w, kv_heads, hd)
    out = torch.empty_like(q).view(batch, tq * h * w, nh, hd)
    for qidx, kidx, mask, table in plan:
        tiles, nq = qidx.shape
        nk = kidx.shape[1]
        # [B, T, n, heads, hd] -> [B*T, heads, n, hd]: per tile the same values Kitchen feeds SDPA
        qt = qf[:, qidx.reshape(-1)].reshape(batch * tiles, nq, nh, hd).transpose(1, 2)
        kt = kf[:, kidx.reshape(-1)].reshape(batch * tiles, nk, kv_heads, hd).transpose(1, 2)
        vt = vf[:, kidx.reshape(-1)].reshape(batch * tiles, nk, kv_heads, hd).transpose(1, 2)
        m = mask if batch == 1 else mask.repeat(batch, 1, 1, 1)
        o = _masked_mpp(qt, kt, vt, m, scale, table if batch == 1 else None)
        if o is None:
            o = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, attn_mask=m, scale=scale, **gqa)
        out[:, qidx.reshape(-1)] = o.transpose(1, 2).reshape(batch, tiles * nq, nh, hd)
    _calls += 1
    return out.view(q.shape)


def _make_window_attention(kitchen):
    original = kitchen.window_attention

    def window_attention(q, k, v, windows, temporal_window=None, clamp=True, scale=None):
        # The keyframe DiT's clamped windows are slower batched through plain
        # SDPA (x2 5.3 -> 5.6 s); they take this route only with the MPP kernel.
        if (q.device.type != "mps" or os.environ.get("ASFP8_RELAYVSR_WINDOW", "1") != "1"
                or (clamp and not _mpp_available(q))
                or torch.is_grad_enabled() or q.dtype not in (torch.float16, torch.bfloat16)
                or q.ndim != 6 or k.ndim != 6 or k.shape != v.shape):
            return original(q, k, v, windows, temporal_window=temporal_window, clamp=clamp, scale=scale)
        # Kitchen's public wrapper normalization
        if windows and isinstance(windows[0], int):
            windows = [windows]
        if len(set(map(tuple, windows))) == 1:
            windows = windows[:1]
        kh = [int(a) for a, _ in windows]
        kw = [int(b) for _, b in windows]
        if temporal_window is None:
            temporal_window = k.shape[1]
        return _window_attention_eager(q, k, v, kh, kw, temporal_window, clamp, scale)

    return window_attention


def install():
    global _installed
    if _installed or os.environ.get("ASFP8_RELAYVSR_FAST", "1") != "1":
        return
    try:
        import comfy.ldm.wan.model_vsr as V
    except ImportError:
        return  # core without RelayVSR
    from . import int8_linear_kernel_mps as int8
    import comfy_kitchen

    # model_vsr reads comfy_kitchen.window_attention at call time; give it a
    # module view with ours so other Kitchen users keep the registry dispatch.
    try:
        from comfy_kitchen.backends.eager import na
        window_ok = all(hasattr(na, n) for n in ("window_attention", "_pick_tiles", "_axis_keys",
                                                 "NA_SCORE_BUDGET"))
    except ImportError:
        window_ok = False
    if window_ok and hasattr(comfy_kitchen, "window_attention"):
        proxy = types.ModuleType("comfy_kitchen")
        proxy.__dict__.update(comfy_kitchen.__dict__)
        proxy.window_attention = _make_window_attention(comfy_kitchen)
        V.comfy_kitchen = proxy

    if os.environ.get("ASFP8_RELAYVSR_INT8") != "1":
        original = V.RelayVSRWanModel.forward_orig

        @functools.wraps(original)
        def forward_orig(self, *args, **kwargs):
            token = int8.stand_down.set(True)
            try:
                return original(self, *args, **kwargs)
            finally:
                int8.stand_down.reset(token)

        V.RelayVSRWanModel.forward_orig = forward_orig
    _installed = True
    print(f"{TAG} RelayVSR on MPS: cached batched window attention; keyframe DiT keeps "
          "ComfyUI's INT8 W8A16 path (faster here). Stock bytes.")
