"""Exact current-API Ideogram 4 attention preparation on MPS / PyTorch 2.14.

The preparation fusion is portable Metal; the D=256 MPP attention kernel needs M5+.

Keep projection hooks, weight casting, the selected attention interface and
all BF16 rounding. The D=256 attention kernel retains PyTorch's math and
writes the following projection's layout directly and removes forced Q/K
loop unrolling. Query caching is slower at this width and stays disabled. Pairs of
simdgroups split the output channels and share one softmax (`_shared_source`).
"""
from contextvars import ContextVar
from pathlib import Path
import os

import torch

from . import torch_mpp_qcache

_installed = False
_dead = False
_attention_dead = False
_library = None
_attention_libraries = {}
_original = _model = None
_calls = _prep_calls = _attention_calls = 0
_scope = ContextVar('ideogram4_exact_attention', default=False)


def _runtime():
    return (os.environ.get('ASFP8_DIT_EXT') == '1'
            and os.environ.get('ASFP8_IDEOGRAM_FAST', '1') == '1'
            and os.environ.get('ASFP8_IDEOGRAM_EXACT', '1') == '1'
            and os.environ.get('PYTORCH_MPS_FAST_MATH', '0') == '0'
            and torch_mpp_qcache._torch_build_supported())


def _lib():
    global _library, _dead
    if _library is None and not _dead:
        try:
            _library = torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())
        except Exception as exc:
            _dead = True
            print(f'[AppleSilicon-Optimized/ideogram4_exact] keeping eager preparation ({exc!r}).')
    return _library


def _prep(qkv, pe, qw, kw, heads, eps):
    # A custom projection/cast may return an unsupported layout or dtype.
    # Reuse its result in the ordinary path instead of invoking it twice.
    global _prep_calls
    if (not _dead and os.environ.get('ASFP8_IDEOGRAM_PREP', '1') == '1'
            and type(qkv) is torch.Tensor and qkv.is_mps
            and qkv.dtype == torch.bfloat16 and qkv.ndim == 3
            and qkv.shape[0] == 1 and heads == 18 and qkv.shape[-1] == 3 * heads * 256
            and qkv.is_contiguous()
            and all(type(w) in (torch.Tensor, torch.nn.Parameter) and w.is_mps
                    and w.dtype == qkv.dtype and w.shape == (256,) and w.is_contiguous()
                    for w in (qw, kw)) and _lib() is not None):
        seq = qkv.shape[1]
        q, k, v = [torch.empty((1, heads, seq, 256), device=qkv.device, dtype=qkv.dtype)
                   for _ in range(3)]
        _library.qkv_prep(qkv, qw, kw, pe, q, k, v, seq, heads, float(eps),
                          threads=(seq * 64, heads, 3), group_size=(64, 1, 1))
        _prep_calls += 1
        return q, k, v
    q, k, v = qkv.view(1, qkv.shape[1], 3, heads, 256).unbind(2)
    q, k = _model.comfy.quant_ops.ck.rms_rope_split_half(q, k, pe, qw, kw, eps)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _attention(self, x, attn_mask, freqs_cis, transformer_options={}):
    global _calls
    if (not _runtime() or torch.is_grad_enabled() or _model.comfy.model_management.in_training
            or type(x) is not torch.Tensor or not x.is_mps or x.dtype != torch.bfloat16
            or x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != 4608
            or not 0 < x.numel() < 2**31 or self.num_heads != 18 or self.head_dim != 256
            or self.norm_q.eps != self.norm_k.eps
            or type(freqs_cis) is not torch.Tensor or not freqs_cis.is_mps
            or freqs_cis.dtype != torch.float32 or not freqs_cis.is_contiguous()
            or freqs_cis.shape != (1, x.shape[1], 1, 128, 2, 2)):
        return _original(self, x, attn_mask, freqs_cis, transformer_options)
    qkv = self.qkv(x)
    q_view, k_view, _ = qkv.view(1, x.shape[1], 3, 18, 256).unbind(2)
    ops = _model.comfy.ops
    with ops.CastBiasWeightContext(self.norm_q, q_view, offloadable=True) as (qw, _):
        with ops.CastBiasWeightContext(self.norm_k, k_view, offloadable=True) as (kw, _):
            q, k, v = _prep(qkv, freqs_cis, qw, kw, 18, self.norm_q.eps)
    token = _scope.set(True)
    try:
        out = _model.optimized_attention_masked(
            q, k, v, 18, attn_mask, skip_reshape=True, transformer_options=transformer_options)
    finally:
        _scope.reset(token)
    _calls += 1
    return self.o(out)


def _attention_source(output_tile=256):
    source = torch_mpp_qcache._source(head_dim=256, cache_query=False)
    # D=256 needs sixteen Q/K fragments. Forcing all iterations to unroll
    # slows the Ultra; let the compiler schedule the loop. Dot products,
    # their order, softmax, and output reductions are unchanged.
    needle = 'MPP_PRAGMA_UNROLL\n        for (short id = 0; id < TD; id++)'
    if source.count(needle) != 1:
        raise RuntimeError('Unrecognized PyTorch Q/K loop')
    source = source.replace(needle, 'for (short id = 0; id < TD; id++)')
    if output_tile == 256:
        return source
    if output_tile != 128:
        raise ValueError('Unsupported Ideogram output tile')
    # Split only the output channels. Each tile retains the complete D=256
    # Q/K dot products, softmax, and the original PV reduction order.
    start = source.index('prefill_attention_mpp(')
    pre, body = source[:start], source[start:]
    changes = {
        'const int head_idx = tid.y;':
            'const int head_idx = tid.y / 2;\n  const int output_offset = (tid.y % 2) * 128;',
        'using otile_t = MPPTile<AccumType, TQ, TD, QFrag_t>;':
            'using otile_t = MPPTile<AccumType, TQ, 8, QFrag_t>;',
        'for (short id = 0; id < TD; id += 2)':
            'for (short id = 0; id < 8; id += 2)',
        'const int V_load_off = ik * kU * v_seq_stride + id * kU;':
            'const int V_load_off = ik * kU * v_seq_stride + id * kU + output_offset;',
        'O += tm * o_seq_stride;': 'O += tm * o_seq_stride + output_offset;',
    }
    for old, new in changes.items():
        if body.count(old) != 1:
            raise RuntimeError('Unrecognized PyTorch output loop: ' + old)
        body = body.replace(old, new)
    return pre + body


def _shared_source():
    """The 128-channel output tile with one softmax per pair of simdgroups.

    Two passes of 128 output channels each repeat Q x K and the softmax, 7 of 12 ms per pass at 2 MP. Here a leader
    simdgroup computes them once, adds its own 128 channels and hands the softmax tile and the rescale factors to a
    follower through threadgroup memory; the follower adds the other 128 channels one key block later. Every product,
    sum and rounding is the original's, in the original's order."""
    s = _attention_source(128)
    start = s.index('prefill_attention_mpp(')
    head, body = s[:start], s[start:]
    def once(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise RuntimeError('Unrecognized PyTorch attention source: ' + old[:60])
        body = body.replace(old, new)

    limit = '[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]]'
    k = head.rindex(limit)
    head = head[:k] + limit.replace('32', '64') + head[k + len(limit):]
    once('const int head_idx = tid.y / 2;\n  const int output_offset = (tid.y % 2) * 128;',
         'const int head_idx = tid.y;\n  const bool follower = simd_group_id >= uint(WM * WN);\n  const uint pair = simd_group_id % uint(WM * WN);\n'
         '  const int output_offset = follower ? 128 : 0;\n  const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());')
    once('const short tm = kU * TQ * simd_group_id;', 'const short tm = kU * TQ * pair;')
    pv = body[body.index('    // O += P @ V.'):body.index('    K += BK * k_seq_stride;')]
    once('  for (int kb = 0; kb < kb_lim; kb++) {\n', '''  using ptile_t = MPPTile<AccumType, TQ, TK, QFrag_t>;
  constexpr short kP = sizeof(ptile_t::val_frags) / sizeof(AccumType);
  threadgroup AccumType share_p[2][WM * WN][32][kP];
  threadgroup AccumType share_f[2][WM * WN][32][kRowsPT];
  // One barrier, reached by every thread in every round: in round kb the leader works on key block kb and writes
  // slot kb & 1 while the follower consumes block kb - 1 from the other slot.
  for (int round = 0; round <= kb_lim; round++) {
  if (follower && round > 0) {
      const int kb = round - 1;
      const bool is_last_k = (kb == NK_aligned);
      ptile_t Stile;
      metal::vec<AccumType, kRowsPT> factor;
      MPP_PRAGMA_UNROLL
      for (short i = 0; i < kP; i++) Stile.elems()[i] = share_p[kb & 1][pair][lane][i];
      MPP_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; i++) factor[i] = share_f[kb & 1][pair][lane][i];
      Otile.template row_bin_op<MulOp>(factor);
      simdgroup_barrier(mem_flags::mem_none);
''' + pv + '''      V += BK * v_seq_stride;
  } else if (!follower && round < kb_lim) {
    const int kb = round;
''')
    once('    Otile.template row_bin_op<MulOp>(factor);\n\n    simdgroup_barrier(mem_flags::mem_none);\n', '''    MPP_PRAGMA_UNROLL
    for (short i = 0; i < kP; i++) share_p[kb & 1][pair][lane][i] = Stile.elems()[i];
    MPP_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) share_f[kb & 1][pair][lane][i] = factor[i];
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);
''')
    once('    K += BK * k_seq_stride;\n    V += BK * v_seq_stride;\n', '    K += BK * k_seq_stride;\n    V += BK * v_seq_stride;\n  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n')
    once('''    rcp[i] = 1.0f / sum_score[i];
  }
''', '''    rcp[i] = 1.0f / sum_score[i];
  }
  // the follower never saw the scores: hand it the final scale
  if (!follower) {
    MPP_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) share_f[kb_lim & 1][pair][lane][i] = rcp[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (follower) {
    MPP_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) rcp[i] = share_f[kb_lim & 1][pair][lane][i];
  }
''')
    return head + body


def maybe_attention(q, k, v, *, output_bshd=False, **kwargs):
    global _attention_dead, _attention_calls
    if (not _scope.get() or _attention_dead or not _runtime() or torch.is_grad_enabled()
            or not torch_mpp_qcache._hardware() or not output_bshd or os.environ.get('ASFP8_IDEOGRAM_ATTN_LAYOUT', '1') != '1'
            or os.environ.get('ASFP8_ATTN_BACKEND') != 'pytorch'
            or any(type(t) is not torch.Tensor or not t.is_mps or t.ndim != 4
                   or t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in (q, k, v))
            or q.shape != k.shape or q.shape != v.shape or q.shape[:2] != (1, 18)
            or q.shape[-1] != 256 or not 2048 <= q.shape[2] <= 32768
            or any(s < 0 for t in (q, k, v) for s in t.stride())
            or any(t.stride(2) >= 2**31 // 64 for t in (q, k, v))
            or kwargs.keys() - {'attn_mask', 'dropout_p', 'is_causal', 'scale', 'enable_gqa'}
            or kwargs.get('attn_mask') is not None or kwargs.get('dropout_p', 0.) != 0.
            or kwargs.get('is_causal', False) or kwargs.get('scale') is not None):
        return None
    try:
        seq = q.shape[2]
        # 256 output channels do not fit the registers: PyTorch's kernel spills them. Two simdgroups own 128 each and
        # share one softmax (28% less time than two separate passes, 2,048 to 16,000 tokens). Same dot products,
        # softmax and reduction order in all three forms: same bytes.
        form = os.environ.get('ASFP8_IDEOGRAM_ATTN_TILE', 'shared')
        form = {'0': 256, '1': 128}.get(form, 'shared')
        if form not in _attention_libraries:
            _attention_libraries[form] = torch.mps.compile_shader(
                _shared_source() if form == 'shared' else _attention_source(form))
        library = _attention_libraries[form]
        params = torch_mpp_qcache._parameters(tuple(q.shape), tuple(k.shape),
                    q.stride(), k.stride(), v.stride(), 256**-.5, True)
        group = 256 if form == 'shared' else 128
        out = torch.empty((1, seq, 18, 256), device=q.device, dtype=q.dtype).transpose(1, 2)
        library.custom_attn(q, k, v, out, params, params, params,
                            threads=(((seq + 63) // 64) * group, 18 * (2 if form == 128 else 1), 1),
                            group_size=(group, 1, 1))
    except Exception as exc:
        _attention_dead = True
        print(f'[AppleSilicon-Optimized/ideogram4_exact] keeping standard SDPA ({exc!r}).')
        return None
    _attention_calls += 1
    return out


def install():
    global _installed, _model, _original
    if _installed or not _runtime() or not torch.backends.mps.is_available():
        return
    import comfy.ldm.ideogram4.model as model
    _model = model
    _original = model.Ideogram4Attention.forward
    model.Ideogram4Attention.forward = _attention
    _installed = True
    print('[AppleSilicon-Optimized/ideogram4_exact] current split-half RoPE'
          + (' and exact attention output layout' if torch_mpp_qcache._hardware() else '')
          + ' enabled.')
