"""Grouped-query attention with MAGI-2's learned zero-value softmax sink.

No external FlashAttention build is required. The fused ATen entry points are
optional because their availability varies between PyTorch distributions.
"""
import torch


# Limit temporary storage for the fp32 sink correction and the portable logits.
_FUSED_ELEMENTS = 8 * 1024**2
_QUERY_ROWS = 2048
_KEY_ROWS = 4096


def _fused(q, k, v, sinks, dst, op, *, grouped, efficient=False):
    """Use the log normalizer returned by PyTorch to add the sink exactly."""
    rows, heads, dim = q.shape
    groups = k.shape[1]
    per_kv = heads // groups
    span = heads if grouped else per_kv
    chunk = max(1, _FUSED_ELEMENTS // (span * dim))
    for h in range(0, heads, span):
        h_slice = slice(h, h + span)
        kv_slice = slice(h // per_kv, (h + span) // per_kv)
        key = k[:, kv_slice].transpose(0, 1).unsqueeze(0)
        val = v[:, kv_slice].transpose(0, 1).unsqueeze(0)
        if not grouped:
            # One KV head shared by a group of query heads. Never materialize
            # copies of the full key and value sequences for each query head.
            key = key.expand(1, span, -1, -1)
            val = val.expand(1, span, -1, -1)
        for start in range(0, rows, chunk):
            sl = slice(start, start + chunk)
            query = q[sl, h_slice].transpose(0, 1).unsqueeze(0)
            args = (None, True) if efficient else ()
            try:
                values, lse = op(query, key, val, *args)[:2]
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError):
                # Some builds export the operator but lack a kernel for
                # this device, head dimension or dtype.
                return False
            # The efficient CUDA kernel pads the row dimension of its LSE.
            norm = lse[0, :, :query.shape[2]].transpose(0, 1)
            mass = torch.sigmoid(norm.float() - sinks[h_slice])
            dst[sl, h_slice].copy_(values[0].transpose(0, 1).float().mul_(mass[..., None]))
            del values, lse, norm, mass
    return True


def _mps_sdpa(q, k, v, sinks):
    """Append a zero-value key with the learned per-head logit. Keep the mask linear in length."""
    rows, heads, _ = q.shape
    bias = q.new_zeros((1, heads, 1, rows + 1))
    bias[0, :, 0, -1].copy_(sinks)
    key = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, 1))
    value = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, 1))
    result = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0), key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0), attn_mask=bias, enable_gqa=True)
    return result[0].transpose(0, 1)


def _tiled(q, k, v, sinks, dst):
    """Exact online softmax in bounded FP32 tiles, including the sink at initialization."""
    rows, heads, dim = q.shape
    per_kv = heads // k.shape[1]
    step = max(1, _QUERY_ROWS // per_kv)
    for group in range(k.shape[1]):
        h = slice(group * per_kv, (group + 1) * per_kv)
        for start in range(0, rows, step):
            sl = slice(start, start + step)
            query = q[sl, h].reshape(-1, dim).float()
            peak = sinks[h].expand(q[sl].shape[0], -1).reshape(-1, 1)
            mass = torch.ones_like(peak)
            acc = torch.zeros_like(query)
            for offset in range(0, rows, _KEY_ROWS):
                ks = slice(offset, offset + _KEY_ROWS)
                scores = torch.mm(query, k[ks, group].float().t()).mul_(dim**-0.5)
                new_peak = torch.maximum(peak, scores.amax(-1, keepdim=True))
                factor = torch.where(peak == new_peak, 1., (peak - new_peak).exp())
                scores.sub_(new_peak).exp_()
                acc.mul_(factor).addmm_(scores, v[ks, group].float())
                mass.mul_(factor).add_(scores.sum(-1, keepdim=True))
                peak = new_peak
                del scores
            dst[sl, h].copy_(acc.div_(mass).reshape(-1, per_kv, dim))


@torch.no_grad()
def attention_with_sinks(q, k, v, sinks, valid, *, mps_attention=None):
    """Attend over the valid prefix of [tokens, heads, dim] and zero all padding."""
    rows, heads, dim = q.shape
    if (not heads or not dim or k.shape != v.shape or k.ndim != 3 or k.shape[0] != rows or k.shape[2] != dim
            or not k.shape[1] or heads % k.shape[1] or sinks.shape != (heads,)
            or not 0 <= valid <= rows):
        raise ValueError("Invalid grouped-query attention shapes or valid length")
    if valid and q.device.type == "mps" and dim == 128 and q.dtype in (torch.float16, torch.bfloat16):
        provider = _mps_sdpa if mps_attention is None else mps_attention
        values = provider(q[:valid], k[:valid], v[:valid], sinks.float())
        # Dense and spatial Metal kernels own their contiguous results.
        # Avoid an additional copy of every head in the unpadded case.
        if (valid == rows and values.shape == q.shape and values.device == q.device
                and values.dtype == q.dtype and values.is_contiguous()
                and all(values.untyped_storage().data_ptr() != src.untyped_storage().data_ptr()
                        for src in (q, k, v))):
            return values
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        out[:valid].copy_(values)
        out[valid:].zero_()
        return out
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    out[valid:].zero_()
    if not valid:
        return out
    q, k, v, sinks = q[:valid], k[:valid], v[:valid], sinks.float()
    options = []
    if q.is_cuda and dim % 8 == 0 and dim <= 256:
        if q.dtype in (torch.float16, torch.bfloat16):
            options.append(("_scaled_dot_product_flash_attention", True, False))
        options.append(("_scaled_dot_product_efficient_attention", False, True))
    elif q.device.type == "cpu":
        options.append(("_scaled_dot_product_flash_attention_for_cpu", False, False))
    for name, grouped, efficient in options:
        op = getattr(torch.ops.aten, name, None)
        if op is not None and _fused(q, k, v, sinks, out[:valid], op, grouped=grouped, efficient=efficient):
            return out
    with torch.autocast(device_type=q.device.type, enabled=False):
        _tiled(q, k, v, sinks, out[:valid])
    return out
