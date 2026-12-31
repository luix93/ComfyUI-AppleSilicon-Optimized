"""Text products from INT8, W4 and W3 ConvRot weights with the BF16 reference arithmetic.

ComfyUI runs text encoders at full precision: a quantized ConvRot layer is converted to
a BF16 matrix and multiplied with `F.linear`. `textgen_cache` keeps those matrices for
the length of a generation, which costs two bytes per parameter of memory (15 GiB for
Qwen3-VL 8B) and leaves each token waiting on twice the memory traffic the checkpoint
needs. This patch reads the packed weights themselves in the one-token steps and keeps
no converted copy.

The bytes are the same because every step of the original is reproduced, not
approximated. Measured on torch 2.15 / macOS 27 and checked again at run time:

- Kitchen decodes a row as a sequential fp32 sum of `q * scale * H`. The kernel runs an
  integer fast Hadamard and rounds `float(sum) * scale`. The two agree on about 99.92%
  of the weights; the positions where they do not are found once per layer, while the
  prompt is processed with the converted matrix anyway, and stored as a short list per row.
  The W3 and W4 decode (asym_w4a8_int8) sums values that fit fp32 exactly, so it needs no list.
- `F.linear` on one row dispatches PyTorch's `gemv_nt<bfloat, _, 8>` (Gemv.h). The kernel
  keeps its lane layout, its interleave and its single rounding.
- `F.linear` on a few rows runs on the matrix unit; its addition tree was recovered with
  three-term probes and is reproduced in ordinary arithmetic (`gemm` in the Metal file).
- For the Qwen3 and Qwen3.5 families the rest of a layer is fused too: RMS norms, q/k norm with RoPE and
  the cache write, the attention of the one query row, SwiGLU and the residual adds.

Every kernel is first run on a layer whose products are pure rounding error, where any other
summation order shows (`selftest`); a machine or PyTorch build that adds differently keeps the
original path. Each layer must also reproduce `F.linear` on two random inputs, and a fused
layer ComfyUI's own output. Anything else (bias, LoRA applied at run time, other layouts and
dtypes) takes the original path.

Steps with 2 to 16 rows (speculative decoding) have a kernel too. It is slower than multiplying
by a converted matrix, so it only runs for layers whose matrix does not fit the cache.

`ASFP8_TEXTGEN_DIRECT=0` disables it, `ASFP8_TEXTGEN_DIRECT_BLOCK=0` only the fused layer.
"""
import functools
import logging
import os
import weakref
from pathlib import Path

import torch

TAG = '[AppleSilicon-Optimized/textgen_direct]'
_libraries = {}
PLAIN = ('bf16',)
W3 = 3  # existing kinds use False for INT8 and True for grouped W4
_luts = {}
_dead = False
last_stats = {}


def enabled():
    return not _dead and os.environ.get('ASFP8_TEXTGEN_DIRECT', '1') == '1'


def library(kind=None, *, wide=False):
    """Compiled kernels: the weight kernels for one (ConvRot block size, weight format) pair or for BF16, or the glue (None)."""
    key = (kind, 16) if wide else kind
    if key not in _libraries:
        define = '' if kind is None else '#define GROUP 256\n#define PLAIN\n' if kind == PLAIN else \
            f'#define GROUP {kind[0]}\n' + ('#define W3\n' if kind[1] == W3 else '#define W4\n' if kind[1] else '')
        if wide:
            define += '#define VERIFY_BANKS 2\n'
        _libraries[key] = torch.mps.compile_shader(define + Path(__file__).with_suffix('.metal').read_text())
    return _libraries[key]


# ---- does this machine's PyTorch add in the order the kernels reproduce? ------------------------------

_selftests = {}


def _noise_layer(kind, device):
    """A layer whose products are nothing but rounding error: the second half of every row is minus the first."""
    from types import SimpleNamespace
    block, grouped = kind
    n, k, half = 1024, 4096, 2048
    generator = torch.Generator().manual_seed(block + grouped)
    if grouped:
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
        if grouped == W3:
            # Complement both bit planes independently. This also probes the
            # installed Kitchen decoder without relying on its private packer.
            codes = torch.randint(0, 256, (n, 3 * k // 8), generator=generator, dtype=torch.int32)
            for plane in (codes[:, :k // 4], codes[:, k // 4:]):
                mid = plane.shape[1] // 2
                plane[:, mid:] = plane[:, :mid] ^ 0xff
        else:
            codes = torch.randint(0, 256, (n, k // 2), generator=generator, dtype=torch.int32)
            codes[:, half // 2:] = codes[:, :half // 2] ^ 0xff      # code i -> 15 - i, the opposite level
        rel = (torch.rand((n, k // 16), generator=generator) * 1.5 + .4).to(torch.float8_e4m3fn)
        rel[:, half // 16:] = rel[:, :half // 16].clone()
        level = torch.tensor([4., 12., 21., 32., 45., 60., 80., 110.])
        if grouped == W3:
            level = level[1::2]
        q = codes.to(torch.uint8).view(torch.int8).to(device)
        rel, book = rel.to(device), torch.cat((-level.flip(0), level)).to(device)
        channel = (torch.rand(n, generator=generator) * 1e-3 + 1e-5).to(device)
        weight = dequantize_w4a8_int8_weight(q, rel, channel, book, None, 16, block, torch.bfloat16)
        params = dict(scale=rel, s_channel=channel, codebook=book, correction=None, group_size=16, mma_packed=False)
        layout = 'AsymW4A8Int8Layout'
    else:
        from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
        q = torch.randint(-127, 128, (n, k), generator=generator, dtype=torch.int8)
        q[:, half:] = -q[:, :half]
        q, scale = q.to(device), (torch.rand((n, 1), generator=generator) * 1e-3 + 1e-5).to(device)
        weight = dequantize_int8_convrot_weight(q, scale, block).to(torch.bfloat16)
        params = dict(scale=scale, convrot=True)
        layout = 'TensorWiseINT8Layout'
    module = SimpleNamespace(bias=None, _full_precision_mm=True, weight=SimpleNamespace(
        _qdata=q, _layout_cls=layout, _params=SimpleNamespace(orig_dtype=torch.bfloat16, convrot_groupsize=block, **params)))
    return module, weight, generator


def selftest(kind, device):
    """(one row, 2..8 rows): whether the kernels give F.linear's bytes where any other order would not."""
    key = (kind, str(device))
    if key not in _selftests:
        _selftests[key] = (False, False)
        try:
            module, weight, generator = _noise_layer(kind, device)
            d = learn(module, weight)
        except (ImportError, RuntimeError, TypeError, ValueError, AttributeError) as err:
            logging.warning('%s %s self-test unavailable, keeping ComfyUI: %s', TAG, kind, err)
            return _selftests[key]
        if d is not None:
            same = {}
            for rows in (1, 2, 3, 5, 8):
                x = torch.randn((1, rows, d.k), generator=generator)
                x[..., d.k // 2:] = x[..., :d.k // 2]
                x = x.to(torch.bfloat16).to(device)
                y = gemv(d, x) if rows == 1 else gemm(d, x)
                same[rows] = torch.equal(y.view(torch.int16), torch.nn.functional.linear(x, weight).view(torch.int16))
            _selftests[key] = (same[1], all(same.values()))
        if not all(_selftests[key]):
            logging.info('%s %s kernels differ from this PyTorch or GPU (one row %s, several rows %s); '
                         'those products keep the original path.', TAG, kind, *_selftests[key])
    return _selftests[key]


# ---- one layer -----------------------------------------------------------------------------------

class Direct:
    """What the kernels need for one INT8 or grouped ConvRot weight, valid while the source tensors are the same.

    It outlives a generation, so it must not keep the weight alive: the source tensors are weak references, and
    `q` and `rel` are only set while a generation runs (`release`). A weight that was unloaded and comes back as
    new tensors is recognized by its checksums."""
    __slots__ = ('sources', 'versions', 'q', 'rel', 'scale', 'off', 'ex', 'n', 'k', 'kind', 'exceptions', 'sums')

    def bind(self, module):
        now = _sources(module)
        self.sources = tuple(None if t is None else weakref.ref(t) for t in now)
        self.versions = tuple(map(_version, now))
        self.q = now[0]
        self.rel = now[1].view(torch.uint8) if self.kind[1] else now[0]

    def same(self, module):
        now = _sources(module)
        return (all((r is None) == (t is None) and (r is None or r() is t) for r, t in zip(self.sources, now))
                and tuple(map(_version, now)) == self.versions)

    def release(self):
        self.q = self.rel = None

    @property
    def args(self):
        return self.q, self.rel, self.scale, self.off, self.ex


def _version(t):
    return None if t is None or torch.is_inference(t) else t._version


def _sources(module):
    """The tensors a prepared layer was built from."""
    weight = module.weight
    params = getattr(weight, '_params', None)
    return tuple(getattr(params, name, None) if name != 'q' else getattr(weight, '_qdata', None)
                 for name in ('q', 'scale', 's_channel', 'codebook'))


def candidate(module, embedding=False):
    """(codes, group scales or None, channel scales, codebook or None, N, K, block) for a weight the kernels can read."""
    weight = getattr(module, 'weight', None)
    params = getattr(weight, '_params', None)
    q, scale, channel, book = _sources(module) if params is not None else (None,) * 4
    if (q is None or getattr(params, 'transposed', False) or params.orig_dtype != torch.bfloat16
            or getattr(module, 'bias', None) is not None
            # ComfyUI multiplies by the converted matrix when either is set; otherwise it quantizes the input too
            or not embedding and not (getattr(module, '_full_precision_mm', False) or getattr(module, 'comfy_force_cast_weights', False))
            or getattr(module, 'pre_quant_scale', None) is not None
            or getattr(module, 'weight_function', None) or getattr(module, 'bias_function', None)
            or getattr(module, 'weight_lowvram_function', None) is not None
            or hasattr(module, '_v')
            or q.ndim != 2 or q.dtype != torch.int8 or q.device.type != 'mps' or not q.is_contiguous()
            or not isinstance(scale, torch.Tensor) or scale.device != q.device):
        return None
    block = getattr(params, 'convrot_groupsize', None)
    layout = getattr(weight, '_layout_cls', None)
    if layout == 'TensorWiseINT8Layout':
        n, k = q.shape
        if (not getattr(params, 'convrot', False) or getattr(params, 'tiled', False) or block not in (16, 64, 256)
                or k % block or k >= 1 << 16 or scale.numel() not in (1, n)):
            return None
        return q, None, scale, None, n, k, block
    if layout == 'AsymW4A8Int8Layout':
        if not isinstance(book, torch.Tensor) or scale.ndim != 2 or not isinstance(channel, torch.Tensor):
            return None
        n, k = q.shape[0], scale.shape[1] * 16
        bits = 3 if book.numel() == 8 else 4
        if bits == 3 and os.environ.get('ASFP8_TEXTGEN_W3', '1') != '1':
            return None
        if (getattr(params, 'mma_packed', False) or params.correction is not None or params.group_size != 16 or block != 256
                or k == 0 or k % 256 or k >= 1 << 16 or book.numel() != 1 << bits or q.shape[1] * 8 != bits * k
                or book.device != q.device
                or scale.dtype != torch.float8_e4m3fn or tuple(scale.shape) != (n, k // 16) or not scale.is_contiguous()
                or channel.numel() != n or channel.device != q.device):
            return None
        return q, scale, channel, book, n, k, block
    return None


def _kind(found):
    return found[6], W3 if found[3] is not None and found[3].numel() == 8 else found[1] is not None


def current(module):
    """The layer's prepared data if it is still about the weight the layer holds now."""
    d = module.__dict__.get('_asfp8_direct')
    if d is None:
        return None
    if getattr(module, 'weight_function', None) or getattr(module, 'weight_lowvram_function', None) is not None:
        return None
    if d.same(module):
        if d.q is None:
            d.bind(module)
        return d
    # Other tensors. An encoder that was offloaded in between is the same weight; a patched one is not.
    found = candidate(module, getattr(module, 'num_embeddings', None) is not None)
    if found is not None and (found[4], found[5], _kind(found)) == (d.n, d.k, d.kind):
        scale = _channel(found)
        if torch.equal(_checksums(found, scale), d.sums) and torch.equal(scale.view(torch.int32), d.scale.view(torch.int32)):
            d.bind(module)
            return d
    module.__dict__.pop('_asfp8_direct', None)
    return None


def _channel(found):
    """Channel scales followed by the codebook levels (zeros for INT8)."""
    q, _, channel, book, n, _, _ = found
    flat = channel.detach().float().reshape(-1)
    flat = flat.expand(n) if flat.numel() == 1 else flat
    return torch.cat((flat, torch.zeros(16, device=q.device) if book is None else book.detach().float().reshape(-1)))


def _checksums(found, scale):
    q, rel, _, _, n, _, _ = found
    out = torch.empty(n, device=q.device, dtype=torch.int32)
    library().checksum(q, q if rel is None else rel.view(torch.uint8), scale, out, q.shape[1] // 4,
                       0 if rel is None else rel.shape[1] // 4, threads=n * 32, group_size=32)
    return out


def plain(weight):
    """The same record for a BF16 matrix, so a fused layer can read uncompressed encoders.

    Valid only while the caller holds the matrix: `part` checks that it is still the one in use."""
    if (type(weight) not in (torch.Tensor, torch.nn.Parameter) or weight.ndim != 2 or weight.dtype != torch.bfloat16
            or weight.device.type != 'mps' or not weight.is_contiguous() or weight.shape[1] % 8 or weight.storage_offset() % 8):
        return None
    d = Direct()
    d.n, d.k = weight.shape
    d.kind, d.q, d.rel = PLAIN, weight, weight
    d.scale = torch.zeros(d.n + 16, device=weight.device)
    d.off = torch.zeros(d.n + 1, device=weight.device, dtype=torch.int32)
    d.ex = torch.zeros(1, device=weight.device, dtype=torch.int32)
    return d


def unmodified(module):
    """No bias, LoRA function or offload slot: the product is F.linear with the module's (converted) weight."""
    return (getattr(module, 'bias', None) is None and not getattr(module, 'weight_function', None)
            and not getattr(module, 'bias_function', None) and getattr(module, 'weight_lowvram_function', None) is None
            and getattr(module, 'pre_quant_scale', None) is None and not hasattr(module, '_v')
            and 'forward' not in module.__dict__ and not module._forward_hooks and not module._forward_pre_hooks)


def part(state, module):
    """What a fused layer reads for this linear now: the quantized weight, or the BF16 matrix in use, or None."""
    if '_asfp8_direct' in module.__dict__:
        return current(module)
    d = state['plain'].get(id(module))
    if d is None:
        w = module.weight
        if type(w) is not torch.nn.Parameter or not unmodified(module):
            return None
        d = plain(w.detach())
        if d is not None:
            d.sources = (w,)
            state['plain'][id(module)] = d
        return d
    return d if unmodified(module) and (d.sources[0] is None or d.sources[0] is module.weight) else None


def adopt(state, module, weight):
    """textgen_cache keeps this converted matrix for the generation: fused layers read it from there."""
    d = plain(weight)
    if d is not None and id(module) not in state['pending']:
        d.sources = (None,)
        state['plain'][id(module)] = d


def _groups(n):
    return dict(threads=((n + 3) // 4) * 128, group_size=128)


def gemv(d, x, residual=None, out=None):
    y = torch.empty((1, 1, d.n), device=x.device, dtype=torch.bfloat16) if out is None else out
    library(d.kind).gemv(*d.args, x, y, x if residual is None else residual, int(residual is not None),
                         d.k, d.n, **_groups(d.n))
    return y


def gemm(d, x):
    """x [1, S, K] -> [1, S, N] for 2..16 verification rows."""
    if not 2 <= x.shape[1] <= 16:
        raise ValueError("the verifier accepts 2 to 16 rows")
    y = torch.empty((1, x.shape[1], d.n), device=x.device, dtype=torch.bfloat16)
    library(d.kind, wide=x.shape[1] > 8).gemm(*d.args, x, y, x.shape[1], d.k, d.n, **_groups(d.n))
    return y


def _reference(found, start, stop):
    """Kitchen's own conversion of rows start..stop to BF16."""
    q, rel, channel, book, n, _, block = found
    if rel is not None:
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
        return dequantize_w4a8_int8_weight(q[start:stop], rel[start:stop], channel[start:stop], book, None, 16, block, torch.bfloat16)
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    return dequantize_int8_convrot_weight(q[start:stop], channel.reshape(-1, 1)[start:stop] if channel.numel() == n else channel,
                                          block).to(torch.bfloat16)


def learn(module, weight=None, embedding=False):
    """Compare Kitchen's converted matrix with the kernel's decode and keep the differences.

    Without `weight` the matrix is converted here in slices, so a vocabulary-sized table is never whole in memory."""
    found = candidate(module, embedding)
    if found is None:
        return None
    q, rel, channel, book, n, k, block = found
    if weight is not None and (type(weight) is not torch.Tensor or weight.dtype != torch.bfloat16
                               or tuple(weight.shape) != (n, k) or not weight.is_contiguous()):
        return None
    d = Direct()
    d.n, d.k, d.kind = n, k, _kind(found)
    d.bind(module)
    d.scale = _channel(found)
    d.sums = _checksums(found, d.scale)
    table = d.scale[n:]
    offsets = torch.zeros(n + 1, dtype=torch.int32)
    rows = max(64, (1 << (28 if weight is not None else 26)) // k)      # bounded scratch
    lists, total, checks = [], 0, []
    generator = torch.Generator().manual_seed(n * 31 + k)
    inputs = [torch.randn((1, 1, k), generator=generator).to(torch.bfloat16).to(q.device) for _ in range(2)]
    start = 0
    while start < n:
        stop = n if n - start < rows + 64 else start + rows      # never a short last slice: its order may differ
        ref = weight[start:stop] if weight is not None else _reference(found, start, stop)
        mine = torch.empty((stop - start, k), device=q.device, dtype=torch.bfloat16)
        library(d.kind).decode(q[start:stop], d.rel[start:stop], d.scale[start:], table, mine, k,
                               threads=((k + 255) // 256 * 32, stop - start), group_size=(32, 1))
        want = ref.view(torch.int16)
        at = (want != mine.view(torch.int16)).nonzero()
        if len(at) > (stop - start) * k // 200:     # 0.5%: this is not the decode the kernel reproduces
            return None
        bits = want[at[:, 0], at[:, 1]].to(torch.int32) & 0xffff
        lists.append(((at[:, 1].to(torch.int32) << 16) | bits).cpu())
        count = torch.bincount(at[:, 0].cpu(), minlength=stop - start).cumsum(0)
        offsets[start + 1:stop + 1] = (count + total).to(torch.int32)
        total += len(at)
        checks.append([torch.nn.functional.linear(x, ref) for x in inputs])
        start = stop
    d.exceptions = total
    d.off = offsets.to(q.device)
    d.ex = torch.cat(lists + [torch.zeros(1, dtype=torch.int32)]).to(q.device)
    for i, x in enumerate(inputs):
        if not torch.equal(gemv(d, x).view(torch.int16), torch.cat([c[i] for c in checks], dim=-1).view(torch.int16)):
            logging.warning('%s a %dx%d layer did not reproduce F.linear; keeping the original path.', TAG, n, k)
            return None
    module.__dict__['_asfp8_direct'] = d
    return d


# ---- one generation ------------------------------------------------------------------------------

MAX_ROWS = 16


@functools.lru_cache(maxsize=32)
def _verified_wide(kind, device):
    # Do not pay for the extra pipeline or affect single-row/short verification
    # when the checkpoint never asks for 9..16 rows.
    try:
        module, weight, generator = _noise_layer(kind, device)
        d = learn(module, weight)
        if d is None:
            return False
        for size in (9, 12, 16):
            x = torch.randn((1, size, d.k), generator=generator)
            x[..., d.k // 2:] = x[..., :d.k // 2]
            x = x.to(device, torch.bfloat16)
            ref = torch.nn.functional.linear(x, weight)
            if not torch.equal(gemm(d, x).view(torch.int16), ref.view(torch.int16)):
                logging.info('%s %s wide verification differs on this GPU; keeping ComfyUI.', TAG, kind)
                return False
        return True
    except (ImportError, RuntimeError, TypeError, ValueError, AttributeError) as err:
        logging.warning('%s wide verification unavailable: %s', TAG, err)
        return False


def _rows(x):
    """Rows of a [..., K] BF16 input the kernels can read in place; 0 when they cannot."""
    if (type(x) is not torch.Tensor or x.dtype != torch.bfloat16 or x.device.type != 'mps'
            or not x.is_contiguous() or torch.is_grad_enabled()):
        return 0
    rows = x.numel() // x.shape[-1]
    return rows if rows == 1 or x.ndim == 3 and x.shape[0] == 1 and rows <= MAX_ROWS else 0


def product(state, module, x):
    """The layer's product from its quantized weight, or None for the original path."""
    rows = _rows(x)
    if not rows or not state['live'] or rows > 1 and id(module) not in state['rows_direct']:
        return None
    d = current(module)
    if d is None or x.shape[-1] != d.k:
        return None
    if rows > 8 and (os.environ.get('ASFP8_TEXTGEN_M16', '1') != '1' or not _verified_wide(d.kind, x.device)):
        return None
    state['rows'] += 1
    y = gemv(d, x) if rows == 1 else gemm(d, x)
    return y if x.ndim == 3 else y.reshape(*x.shape[:-1], d.n)


def _override(state, module, name, wrapper):
    had = name in module.__dict__
    state['overrides'].append((module, name, wrapper, getattr(module, name), had))
    setattr(module, name, wrapper)


def _wrap_linear(state, module):
    import comfy.ops as ops
    original = module.forward

    @functools.wraps(original)
    def forward(x, *args, **kwargs):
        if not args and not kwargs:
            y = product(state, module, x)
            if y is not None:
                ops.run_every_op()
                return y
        return original(x, *args, **kwargs)
    _override(state, module, 'forward', forward)


def _table_rows(found, ids):
    """Rows of the converted embedding table: Kitchen's decode of the selected rows only.

    The table's matrix product adds in sequence; a product of fewer than 64 rows may not, so short
    selections are repeated up to that."""
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    q, _, scale, _, n, k, block = found
    flat = ids.reshape(-1)
    count = flat.numel()
    take = flat if count >= 64 else flat.repeat((64 + count - 1) // count)
    rows = dequantize_int8_convrot_weight(q[take], scale.reshape(-1)[take].unsqueeze(1) if scale.numel() == n else scale, block)
    return rows[:count].to(torch.bfloat16).reshape(*ids.shape, k)


def _wrap_embedding(state, module):
    """Token lookups decode the rows they need instead of the whole table (1-2 GiB for a 4096-wide encoder)."""
    original = module.forward_comfy_cast_weights

    @functools.wraps(original)
    def forward(input, out_dtype=None):
        found = candidate(module, True) if state['live'] and id(module) not in state['tables_kept'] else None
        if (found is None or found[1] is not None or type(input) is not torch.Tensor or input.device != found[0].device
                or input.dtype not in (torch.int64, torch.int32) or not 0 < input.numel() <= 65536
                or getattr(module, 'max_norm', None) is not None):
            return original(input, out_dtype=out_dtype)
        sources = _sources(module)
        stamp = (tuple(map(id, sources)), tuple(map(_version, sources)))
        if module.__dict__.get('_asfp8_table_ok') != stamp:     # first lookup: picked rows against a converted slice
            size = min(found[4], 4096)
            whole = _reference(found, 0, size)
            for count in (1, 5, 100):
                ids = torch.randint(0, size, (1, count), generator=torch.Generator().manual_seed(count)).to(input.device)
                if not torch.equal(_table_rows(found, ids)[0].view(torch.int16), whole[ids[0]].view(torch.int16)):
                    state['tables_kept'].add(id(module))
                    logging.warning('%s token rows did not match the converted table; keeping the table.', TAG)
                    return original(input, out_dtype=out_dtype)
            module.__dict__['_asfp8_table_ok'] = stamp
        out = _table_rows(found, input)
        return out if out_dtype is None else out.to(dtype=out_dtype)
    _override(state, module, 'forward_comfy_cast_weights', forward)


_heads_wrapped = False


def _wrap_tied_heads():
    """The output product of an encoder that reuses its embedding table (`BaseGenerate.logits`, `BaseQwen3.logits`).

    Wrapped on the base classes: what a model adds around it (Gemma caps its logits) still runs."""
    global _heads_wrapped
    if _heads_wrapped:
        return
    import inspect
    from comfy.text_encoders import llama, qwen3vl
    from . import textgen_cache
    plain = [inspect.unwrap(c.logits) for c in (llama.BaseGenerate, llama.BaseQwen3)]
    for owner in (llama.BaseGenerate, llama.BaseQwen3, qwen3vl.Qwen3VL):    # qwen3vl_decode wraps the last one itself
        original = owner.__dict__.get('logits')
        if original is None or inspect.unwrap(original) not in plain:
            continue

        @functools.wraps(original)
        def logits(self, x, _original=original):
            scope = textgen_cache._scope.get()
            state = None if scope is None else scope.get('direct')
            if state is not None and type(x) is torch.Tensor and x.ndim == 3 and not hasattr(self.model, 'lm_head'):
                table = getattr(self.model, 'embed_tokens', None)
                if id(table) in state['tied']:
                    y = product(state, table, x[:, -1:].contiguous())
                    if y is not None:
                        return y
            return _original(self, x)
        owner.logits = logits
    _heads_wrapped = True


def _find_tied_tables(state, model):
    from comfy.text_encoders import llama
    for owner in model.modules():
        inner = getattr(owner, 'model', None)
        table = getattr(inner, 'embed_tokens', None)
        if isinstance(owner, (llama.BaseGenerate, llama.BaseQwen3)) and id(table) in state['pending'] \
                and not hasattr(inner, 'lm_head') and (current(table) is not None or learn(table, None, True) is not None):
            state['tied'].add(id(table))


def speculative(model, mtp):
    """Budget for multi-row verification by either a native MTP head or DFlash.

    Muse-Glimmer only has the latter. One-token GEMV would discard its
    prepared weights and force a fresh conversion on every verified block.
    Comfy normalizes the UI's auto/off values to True/False.
    """
    if not mtp or mtp == 'off':
        return False
    draft = mtp in ('dflash auto', 'dflash8', 'dflash16')
    for module in model.modules():
        if (draft or mtp is True or mtp == 'auto') and getattr(module, 'dflash', None) is not None:
            return True
        if not draft and getattr(module, 'mtp', None) is not None and hasattr(module, '_generate_mtp'):
            return True
    return False


def several_rows():
    """ASFP8_TEXTGEN_DIRECT_ROWS: 1 and 0 force or forbid the several-row kernel, anything else decides by memory."""
    return {'1': True, '0': False}.get(os.environ.get('ASFP8_TEXTGEN_DIRECT_ROWS', 'auto'))


def attach(model, rows=False):
    """Route the one-row products of this model through the kernels until `detach`; with `rows`, 2 to 16 rows too."""
    if not enabled() or os.environ.get('PYTORCH_MPS_FAST_MATH', '0') != '0':
        return None
    state = dict(live=True, overrides=[], rows=0, blocks=0, learned=0, pending={}, seen=set(), rows_direct=set(),
                 tables_kept=set(), tied=set(), plain={}, rope=(None, None))
    from . import ops_bias_fp8
    for module in model.modules():
        table = getattr(module, 'num_embeddings', None) is not None
        # The lookup and the tied output product use a BF16 table because ops_bias_fp8 converts it in the cast.
        if table and not ops_bias_fp8._installed or not table and getattr(module, 'out_features', None) is None:
            continue
        found = candidate(module, table)
        if (found is None or module._forward_hooks or module._forward_pre_hooks or 'forward' in module.__dict__
                or not selftest(_kind(found), found[0].device)[0]):
            continue
        state['pending'][id(module)] = module
        (_wrap_embedding if table else _wrap_linear)(state, module)
    from . import textgen_block
    if not state['pending']:
        # nothing to read in place, but a BF16 or FP8 encoder still gains from the fused layers
        textgen_block.attach(state, model)
        return state if state['overrides'] else None
    _wrap_tied_heads()
    _find_tied_tables(state, model)
    if rows:
        # The output layer is read through its converted matrix by the verify step, so that one is still kept.
        heads = {id(getattr(m, 'lm_head', None)) for m in model.modules()}
        for key, module in state['pending'].items():
            if key not in heads and getattr(module, 'out_features', None) is not None:
                no_room(state, module)
    textgen_block.attach(state, model)
    return state


def converted(state, module, weight):
    """The cast produced this layer's BF16 matrix. True: the kernels have what they need, do not keep it.

    The first time is the prompt. A layer converted again is used with several rows per step (speculative
    decoding), where the kernels are slower than the matrix: then it is kept, memory permitting."""
    if not state['live']:
        return True         # the reference pass of a check: convert, use once, drop
    if id(module) not in state['pending'] or id(module) in state['seen'] and id(module) not in state['rows_direct']:
        return False
    if id(module) in state['tables_kept']:
        return False
    state['seen'].add(id(module))
    if current(module) is not None or getattr(module, 'num_embeddings', None) is not None:
        return True         # a table is needed whole at most once: lookups decode rows, a tied head reads the codes
    d = learn(module, weight)
    if d is None:
        return False
    state['learned'] += 1
    return True


def no_room(state, module):
    """The matrix does not fit: multiply the several-row steps from the quantized weight as well."""
    found = candidate(module)
    if (found is not None and several_rows() is not False and found[5] % 256 == 0 and found[4] >= 1024
            and selftest(_kind(found), found[0].device)[1]):
        state['rows_direct'].add(id(module))


def detach(state):
    state['live'] = False
    state['plain'].clear()
    for module in state['pending'].values():
        d = module.__dict__.get('_asfp8_direct')
        if d is not None:
            d.release()
    for module, name, wrapper, previous, had in reversed(state['overrides']):
        if module.__dict__.get(name) is wrapper:
            if had:
                setattr(module, name, previous)
            else:
                delattr(module, name)
    last_stats.clear()
    last_stats.update({k: state[k] for k in ('rows', 'blocks', 'learned')}, rows_direct=len(state['rows_direct']))
    if state['rows'] or state['blocks']:
        logging.info('%s read the quantized weights directly: %d products, %d fused layers%s.', TAG, state['rows'],
                     state['blocks'], f", {len(state['rows_direct'])} layers without a converted copy" if state['rows_direct'] else '')


def disable(reason):
    global _dead
    _dead = True
    logging.warning('%s disabled: %s', TAG, reason)
