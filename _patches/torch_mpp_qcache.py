"""Exact query-load hoisting for PyTorch 2.14/2.15 MPP attention on M5+ GPUs.

Uses installed, hash-checked PyTorch headers. Q loads move outside the key
loop. Long H3 sequences additionally adjust dispatch order and one scheduling
barrier; tile sizes, MMA arithmetic, softmax and reduction order stay intact.
The bounded parameter cache holds at most 16 KiB, never activations.
"""
import functools
import hashlib
import math
import os
from pathlib import Path
import re
import struct

import torch

_TORCH_GIT = '08187d9e0fba026dc8217405802ab5381dc88d90'
_TORCH_BUILDS = {
    '2.14.0': _TORCH_GIT,
    '2.14.1': '5c4886908584029761b579af026dcfb627c84070',
    '2.15.0': 'd0f2af8b66b20da4baa50644c0cd3f887a2eae2e',
}
_SOURCE_HASH = '823c0df0b306a2a82b4c8903439e2b4b70bedb86c28b8f720adb92fb22892cff'
# Expanded MPP header text per release. 2.15.0 changes only the MPP include
# guards and adds FP8/complex helpers to c10/metal; the prefill kernel itself
# (PrefillAttention.h, MppAttention.h body, accum_t/ceil_div/max) is unchanged.
_SOURCE_HASHES = {
    '2.14.0': _SOURCE_HASH,
    '2.14.1': _SOURCE_HASH,
    '2.15.0': 'a26c125a7ce5600248b237a45a2687256adda3a2fd4070c873bbb56afc59f5b0',
}
# Releases that carry the complete-sampler validation first done on 2.14.1.
_CURRENT_RELEASES = ('2.14.1', '2.15.0')
_library = None
_half_library = None
_h3_long_library = None
_direct3d_libraries = {}
_dead = False
_calls = 0


def torch_release():
    return torch.__version__.split('+')[0]


def current_torch():
    """A reviewed build at the 2.14.1 validation level (2.14.1 or 2.15.0)."""
    return torch_release() in _CURRENT_RELEASES and _torch_build_supported()


def _torch_build_supported():
    """Keep each tested wheel pinned to its actual source revision."""
    revision = _TORCH_BUILDS.get(torch.__version__.split('+')[0])
    return revision is not None and torch.version.git_version == revision


@functools.lru_cache(maxsize=1)
def _hardware():
    """M5-or-newer matrix units: needed by the MPP attention kernels here.

    Portable-Metal routes must not call this; they run on any Apple Silicon.
    """
    from ._common import has_matrix_units
    return has_matrix_units()


@functools.lru_cache(maxsize=1)
def _ultra():
    """Ultra-tier matrix-unit GPU: only for tile/schedule tuning measured there."""
    from ._common import is_ultra
    return is_ultra()


def _source(dtype='bfloat', *, head_dim=128, cache_query=True, h3_long=False, skip_masked=False,
            window_geometry=False):
    root = Path(torch.__file__).parent / 'include'
    seen = set()
    def expand(name):
        if name in seen:
            return ''
        seen.add(name)
        source = (root / name).read_text()
        if name.endswith('MppAttention.h'):
            source = source[:source.index('#define instantiate_mpp_attn_arch')] + '\n#endif\n#endif\n'
        if name.endswith('PrefillAttention.h'):
            source = source[:source.index('#define instantiate_attn(')] + '\n#endif\n'
        source = re.sub(r'#include <((?:ATen|c10)/[^>]+)>', lambda m: expand(m[1]), source)
        return source.replace('#pragma once', '')
    source = ('#include <metal_stdlib>\nusing namespace metal;\n'
              + expand('c10/metal/utils.h')
              + expand('ATen/native/mps/kernels/MppAttention.h'))
    if hashlib.sha256(source.encode()).hexdigest() != _SOURCE_HASHES.get(torch_release()):
        raise RuntimeError('PyTorch MPP headers differ from the validated build')
    start = source.index('prefill_attention_mpp(')
    prefix, body = source[:start], source[start:]
    before = '  for (int kb = 0; kb < kb_lim; kb++) {'
    load = '''  MPPTile<T, 1, 1, QFrag_t> Qcache[TD];
  MPP_PRAGMA_UNROLL
  for (short id = 0; id < TD; id++) {
    if (!align_Q && is_last_q) Qcache[id].load_rows(Q + id*kU,q_seq_stride,lim_rows_q);
    else Qcache[id].load(Q + id*kU,q_seq_stride);
  }
'''
    old_load = '''          if (!align_Q && is_last_q) {
            Qtile.load_rows(Q + Q_load_off, q_seq_stride, lim_rows_q - iq * kU);
          } else {
            Qtile.load(Q + Q_load_off, q_seq_stride);
          }
'''
    assert body.count(before) == body.count(old_load) == 1
    if cache_query:
        body = body.replace(before, load + before).replace(
            '          MPPTile<T, 1, 1, QFrag_t> Qtile;',
            '          thread auto& Qtile = Qcache[id];').replace(old_load, '')
    if h3_long:
        # Scheduling only: every QK/PV operation and softmax reduction retains
        # its original order. Keep the final cooperative-tensor drain intact.
        replacements = {
            'const int head_idx = tid.y;\n  const int block_idx = tid.x;':
                'const int head_idx = tid.x;\n  const int block_idx = tid.y;',
            'if (id == 4) {\n            threadgroup_barrier(mem_flags::mem_none);':
                'if (id == 6) {\n            threadgroup_barrier(mem_flags::mem_none);',
        }
        for old, new in replacements.items():
            assert body.count(old) == 1
            body = body.replace(old, new)
    assert dtype in ('bfloat', 'half')
    if skip_masked:
        # Boolean-masked attention that skips key blocks the mask hides from
        # all 16 rows of a simdgroup. Such a block adds exp2(-inf) = 0 to the
        # running sum and 0 @ V to the output, and rescales both by
        # exp2(0) = 1 (ExpSubOp/factor keep a fully masked row at 0), so the
        # result is unchanged; the QK and PV MMAs are not issued. matmul2d
        # runs with simdgroup scope and BD <= 96 has no barrier in the loop.
        assert head_dim in (64, 96) or (head_dim == 128 and window_geometry)
        skip = '''    {
      const int srow = block_idx * BQ + tm + (simd_lane >> 1);
      const int scol = kb * BK + (simd_lane & 1) * 16;
      bool seen = false;
      if (srow < qL) {
        const device MaskType* mrow = mask + srow * mask_params->M_strides[2];
        for (short j = 0; j < 16; j++) {
          const int c = scol + j;
          seen = seen || (c < kL && bool(mrow[c]));
        }
      }
      if (!simd_any(seen)) {
        K += BK * k_seq_stride;
        V += BK * v_seq_stride;
        continue;
      }
    }
'''
        if window_geometry:
            # Bit-packed boolean mask: `mask` points at the tile's [qL, W] words
            # (W = M_strides[2] = ceil(kL / 32)), bit b of word (r, kb) being
            # mask[r, 32 * kb + b]. Key blocks are 32-aligned, so each fragment
            # row needs one word and the skip test one word per row.
            skip = '''    {
      const int srow = block_idx * BQ + tm + (simd_lane & 15);
      const device uint* bits = (const device uint*)mask;
      const uint word = (simd_lane < 16 && srow < qL)
          ? bits[srow * int(mask_params->M_strides[2]) + kb] : 0u;
      bool live = simd_any(word != 0u);
#if ASFP8_UNIFORM_SKIP
      // BD == 128 has a threadgroup barrier in the P@V loop: all simdgroups
      // of the threadgroup must take the same branch, so skip only blocks
      // dead for all 64 rows.
      threadgroup bool asfp8_live[4];
      if (simd_lane == 0) asfp8_live[simd_group_id] = live;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      live = asfp8_live[0] || asfp8_live[1] || asfp8_live[2] || asfp8_live[3];
      threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
      if (!live) {
        K += BK * k_seq_stride;
        V += BK * v_seq_stride;
        continue;
      }
    }
'''
            prefix = ('#define ASFP8_UNIFORM_SKIP ' + ('1' if head_dim == 128 else '0') + '\n') + prefix
            start = body.index('          mfrag_t mfrag;')
            end = body.index('          thread auto& fg = Stile.frag_at(iq, ik);', start)
            body = body[:start] + '''          mfrag_t mfrag;
          {
            using F_t = typename mtile_t::MPPFrag_t;
            const short2 sc = F_t::get_coord();
            const device uint* bits = (const device uint*)mask;
            const int words = int(mask_params->M_strides[2]);
            MPP_PRAGMA_UNROLL
            for (short i = 0; i < F_t::kElemRows; i++) {
              const int r = row_pos + i * F_t::kElemRowsJump + sc.y;
              const uint word = r < qL ? bits[r * words + kb] : 0u;
              MPP_PRAGMA_UNROLL
              for (short j = 0; j < F_t::kElemCols; j++) {
                const int c = col_pos + F_t::col_offset(j) + sc.x;
                mfrag[i * F_t::kElemCols + j] = c < kL && ((word >> uint(c & 31)) & 1u);
              }
            }
          }
''' + body[end:]
        loop = '  for (int kb = 0; kb < kb_lim; kb++) {\n    const bool is_last_k = (kb == NK_aligned);\n'
        assert body.count(loop) == 1
        body = body.replace(loop, loop + skip)
        sig = '    uint simd_group_id [[simdgroup_index_in_threadgroup]],'
        assert body.count(sig) == 1
        body = body.replace(sig, sig + '\n    uint simd_lane [[thread_index_in_simdgroup]],')
        return (prefix + body + '\ninstantiate_kernel("masked_attn", prefill_attention_mpp, '
                f'{dtype}, 64, 32, {head_dim}, 4, 1, true, false, true, bool);\n')
    assert head_dim in (96, 128, 256)
    return (prefix + body + '\ninstantiate_kernel("custom_attn", prefill_attention_mpp, '
            f'{dtype}, 64, 32, {head_dim}, 4, 1, false, false, true, {dtype});\n')


@functools.lru_cache(maxsize=128)
def _parameters(shape, keys, qstride, kstride, vstride, scale, output_bshd=False):
    b, h, seq, dim = shape
    output_stride = (h * seq * dim, dim, h * dim) if output_bshd else (h * seq * dim, seq * dim, dim)
    raw = struct.pack('=6i2f12q', b, h, dim, seq, keys[2], h // keys[1],
                      scale, 1., *qstride[:3], *kstride[:3], *vstride[:3], *output_stride)
    return torch.tensor(list(raw), dtype=torch.uint8, device='mps')


def _qwen_edit(q, k):
    # A full-resolution reference roughly doubles K/V for Qwen image edits.
    # Short text-only prefixes did not benefit from query caching.
    return (q.shape[1:] == (32, 4096, 128) and k.shape[1] == 32
            and 8192 <= k.shape[2] <= 12288
            and os.environ.get('ASFP8_QWEN21_FAST', '1') == '1'
            and os.environ.get('ASFP8_QWEN21_ATTN', '1') == '1')


def _qwen_large(q, k):
    # Qwen-Image 2.1 from about 2 MP: target-only queries against the cached
    # text prefix plus the target. Query caching is 8-15% faster per call
    # here with the same bytes; at 1 MP attention is too small a share of the
    # step for it to show end to end.
    return (q.shape[1] == k.shape[1] == 32
            and 8192 <= q.shape[2] <= k.shape[2] <= 32768
            and os.environ.get('ASFP8_QWEN21_FAST', '1') == '1'
            and os.environ.get('ASFP8_QWEN21_ATTN', '1') == '1')


def _ltx25(q, k):
    return (q.shape[1] == k.shape[1] == 32 and q.shape[2:] == k.shape[2:]
            and q.shape[2] >= 3520
            and os.environ.get('PYTORCH_MPS_FAST_MATH', '0') == '0'
            and os.environ.get('ASFP8_LTX25_FAST', '1') == '1'
            and os.environ.get('ASFP8_LTX25_ATTN', '1') == '1')


def _wan(q, k):
    return (q.dtype == torch.float16 and q.shape[0] in (1, 2)
            and q.shape[:2] == k.shape[:2] and q.shape[1] == 40
            and q.shape[-1] == k.shape[-1]
            and (q.shape[2] == k.shape[2] or (k.shape[2] == 512
                 and os.environ.get('ASFP8_WAN_CROSS_ATTN', '1') == '1'))
            and os.environ.get('ASFP8_DIT_EXT') == '1'
            and os.environ.get('ASFP8_WAN_FAST', '1') == '1'
            and os.environ.get('ASFP8_WAN_EXACT', '1') == '1'
            and os.environ.get('ASFP8_WAN_ATTN', '1') == '1'
            and os.environ.get('PYTORCH_MPS_FAST_MATH', '0') == '0')


def _trellis2(q, k):
    """Trellis 2 / Pixal3D dense self-attention inside its sampler scope."""
    from . import trellis2_mps
    return (trellis2_mps.scope.get() and q.shape[0] in (1, 2)
            and q.shape[1] == k.shape[1] == 12 and q.shape[2:] == k.shape[2:]
            and os.environ.get('PYTORCH_MPS_FAST_MATH', '0') == '0'
            and os.environ.get('ASFP8_TRELLIS2_FAST', '1') == '1'
            and os.environ.get('ASFP8_TRELLIS2_ATTN', '1') == '1')


def _direct3d(q, k):
    """Direct3D-V3 inside its sampler scope, FP16 (v1.0) or BF16 (v1.1) at 96 per head: split-window self-attention (8 heads, windows
    from 4,096 tokens) and cross-attention (16 heads, queries against at least 1,024 image tokens)."""
    from . import direct3d_fast
    return (direct3d_fast.scope.get() and q.dtype in (torch.float16, torch.bfloat16) and q.shape[0] in (1, 2)
            and q.shape[-1] == k.shape[-1] == 96 and q.shape[1] == k.shape[1] and q.shape[2] >= 4096
            # self: measured 7-15% faster from 4,096 tokens, slower below about 3,000
            # cross: 1.45x at 6,221 x 1,029, 1.5x at 25,373 x 4,101, 1.09x at 57,661 x 9,221
            and ((q.shape[1] == 8 and q.shape[2] == k.shape[2])
                 or (q.shape[1] == 16 and 1024 <= k.shape[2] <= q.shape[2]))
            and os.environ.get('PYTORCH_MPS_FAST_MATH', '0') == '0'
            and os.environ.get('ASFP8_DIRECT3D_FAST', '1') == '1'
            and os.environ.get('ASFP8_DIRECT3D_ATTN', '1') == '1')


def _yue2(q, k):
    from . import yue2_fast
    return (yue2_fast._acoustic_scope.get()
            and yue2_fast._enabled('ATTN')
            and q.shape[1] == 16 and k.shape[1] == 8
            and 2048 <= q.shape[2] <= 4096
            and q.shape[2] <= k.shape[2] <= 8192)


def _supports(q, k, v, kwargs, *, h3_protected=False):
    if (_dead or os.environ.get('ASFP8_MPP_QCACHE', '1') != '1'
            or os.environ.get('ASFP8_ATTN_BACKEND') != 'pytorch'
            or torch.is_grad_enabled()
            or not _torch_build_supported()):
        return False
    if any(type(t) is not torch.Tensor or not t.is_mps
           or t.ndim != 4 for t in (q, k, v)):
        return False
    wan = _wan(q, k)
    trellis = _trellis2(q, k)
    direct3d = _direct3d(q, k)
    # H3 long clips are validated through 65,536 tokens; other families keep
    # their existing limit. Kernel arithmetic and tile geometry are unchanged.
    # Direct3D-V3's cross-attention is checked at 57,661 queries; its windows stay within 32,768.
    max_tokens = 65536 if q.shape[1] == k.shape[1] == 56 or (direct3d and q.shape[1] == 16) else 32768
    dtype = q.dtype if direct3d else torch.float16 if wan else torch.bfloat16
    if (any(t.dtype != dtype
            or t.ndim != 4 or t.stride(-1) != 1 for t in (q, k, v))
            or (q.shape[0] != 1 and not (wan or trellis or direct3d)) or q.shape[-1] != (96 if direct3d else 128)
            or not 2048 <= q.shape[2] <= max_tokens or k.shape != v.shape
            or k.shape[0] != q.shape[0] or k.shape[-1] != q.shape[-1]
            or not (wan or trellis or direct3d or _qwen_edit(q, k) or _qwen_large(q, k) or _ltx25(q, k) or _yue2(q, k) or (
                h3_protected and q.shape[1] == k.shape[1] == 56
                and q.shape[2] <= k.shape[2] <= 65536
                and current_torch()
                and os.environ.get("PYTORCH_MPS_FAST_MATH", "0") == "0"
                and os.environ.get("ASFP8_H3_PREFIX_QCACHE", "1") == "1") or (
                k.shape[2:] == q.shape[2:]
                and (q.shape[1], k.shape[1]) in ((30, 30), (48, 12), (56, 56))))
            # Batch/head pointers use int64 strides. Only the in-tile row
            # offset is narrowed to int32 by the underlying MPP kernel.
            or any(s < 0 for t in (q, k, v) for s in t.stride())
            or any(t.stride(2) >= 2**31 // 64 for t in (q, k, v))):
        return False
    if (kwargs.keys() - {'attn_mask', 'dropout_p', 'is_causal', 'scale', 'enable_gqa'}
            or kwargs.get('attn_mask') is not None or kwargs.get('dropout_p', 0.) != 0.
            or kwargs.get('is_causal', False)
            or (q.shape[1] != k.shape[1] and not kwargs.get('enable_gqa', False))):
        return False
    scale = kwargs.get('scale')
    return (scale is None or type(scale) in (float, int) and math.isfinite(scale)) and _hardware()


def _h3_long_schedule(q, k):
    # The scheduling refinement has complete-sampler validation on 2.14.1/2.15.0.
    # Older validated query-cache builds retain their preceding schedule.
    # Measured faster from 8,192 tokens (about 1-5%, same bytes at every
    # length); below about 6,000 the default schedule is 1% faster.
    return (current_torch()
            and q.shape[1] == k.shape[1] == 56
            and 8192 <= q.shape[2] <= 65536
            and os.environ.get('ASFP8_H3_LONG_ATTN', '1') == '1')


def maybe_attention(q, k, v, *, output_bshd=False, h3_protected=False, **kwargs):
    global _library, _half_library, _h3_long_library, _dead, _calls
    if not _supports(q, k, v, kwargs, h3_protected=h3_protected):
        return None
    try:
        wan = _wan(q, k)
        h3_long = _h3_long_schedule(q, k)
        if h3_long:
            if _h3_long_library is None:
                _h3_long_library = torch.mps.compile_shader(_source(h3_long=True))
            library = _h3_long_library
        elif _direct3d(q, k):
            library = _direct3d_libraries.get(q.dtype)
            if library is None:
                name = 'half' if q.dtype == torch.float16 else 'bfloat'
                library = _direct3d_libraries[q.dtype] = torch.mps.compile_shader(_source(name, head_dim=96))
                print(f'[AppleSilicon-Optimized/mpp_qcache] exact Direct3D-V3 {name} query-load hoisting enabled.')
        elif wan:
            if _half_library is None:
                _half_library = torch.mps.compile_shader(_source('half'))
                print('[AppleSilicon-Optimized/mpp_qcache] exact Wan FP16 query-load hoisting enabled.')
            library = _half_library
        else:
            if _library is None:
                _library = torch.mps.compile_shader(_source())
                print('[AppleSilicon-Optimized/mpp_qcache] exact PyTorch MPP query-load hoisting enabled.')
            library = _library
        scale = kwargs.get('scale')
        direct3d = _direct3d(q, k)
        output_bshd = output_bshd and (wan or direct3d or _qwen_edit(q, k) or _qwen_large(q, k) or _ltx25(q, k) or _yue2(q, k))
        params = _parameters(tuple(q.shape), tuple(k.shape), q.stride(), k.stride(), v.stride(),
                             q.shape[-1]**-.5 if scale is None else float(scale), output_bshd)
        if output_bshd:
            out = torch.empty((q.shape[0], q.shape[2], q.shape[1], q.shape[3]),
                              device=q.device, dtype=q.dtype).transpose(1, 2)
        else:
            out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        query_groups = (q.shape[2] + 63) // 64
        threads = ((q.shape[1] * 128, query_groups, q.shape[0]) if h3_long
                   else (query_groups * 128, q.shape[1], q.shape[0]))
        library.custom_attn(q, k, v, out, params, params, params,
                            threads=threads,
                            group_size=(128, 1, 1))
        _calls += 1
        return out
    except Exception as exc:
        _dead = True
        _parameters.cache_clear()
        print(f'[AppleSilicon-Optimized/mpp_qcache] disabled ({exc!r}); using PyTorch SDPA.')
        return None
