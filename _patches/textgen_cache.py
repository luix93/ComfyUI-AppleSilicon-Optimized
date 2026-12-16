"""Generation-scoped prepared-weight cache for every text-generating encoder on MPS.

ComfyUI's `TextGenerate` nodes run an autoregressive loop over the text encoder.
On MPS a quantized or scaled checkpoint (INT8 ConvRot, 4-bit, FP8) is converted
to floating weights inside `comfy.ops.cast_bias_weight` on every forward, so each
generated token repeats the conversion of the whole model. That conversion, not
the matrix products, is most of the time per token.

While one `CLIP.generate` call runs, this patch keeps the converted weights that
`cast_bias_weight` returns and hands the same tensors back for later tokens. The
conversion, the matrix products, attention, sampling and RNG are ComfyUI's own:
only the repetition is removed. It covers every encoder class and the
multi-token-prediction (MTP) decode, because it works at the cast, not per model.

The same scope keeps RMSNorm's `weight + 1` (Qwen3.5, Gemma), which ComfyUI
recomputes on every call.

Weights that need no conversion (a BF16 checkpoint already on the GPU) are
returned as they are and never copied. The cache holds about two bytes per
converted parameter. Before filling it, ComfyUI's own `free_memory` is asked for
that room, so an idle diffusion model is unloaded when the machine needs it; the
encoder itself is kept. What still does not fit stays uncached and converts per
token as before. Everything is released when generation ends, including on
errors and cancellation.

`ASFP8_TEXTGEN_CACHE=0` disables it. `ASFP8_TEXTGEN_CACHE_GIB` caps the cache.
`ASFP8_TEXTGEN_TRIM` (auto, 1, 0) controls returning idle Metal buffers to macOS
during the conversions and after generation; auto does it only when holding the
cache leaves less than max(16 GiB, 15% of RAM) available.
"""
import contextlib
import functools
import inspect
import logging
import math
import os
from contextvars import ContextVar
from threading import RLock

import torch

from . import textgen_direct

TAG = '[AppleSilicon-Optimized/textgen]'
GIB = 2**30
_NAMES = ('s', 'input', 'dtype', 'device', 'bias_dtype', 'offloadable',
          'compute_dtype', 'want_requant')

_scope = ContextVar('apple_silicon_textgen_cache', default=None)
_installed = False
_last_stats = {}
_lock = RLock()
_users = 0
_active_cast = None


def active():
    """True while a generation owns the cache (other per-model caches stand down)."""
    return _scope.get() is not None


def _enabled():
    return os.environ.get('ASFP8_TEXTGEN_CACHE', '1') == '1' and not torch.is_grad_enabled()


def user_limit():
    """ASFP8_TEXTGEN_CACHE_GIB in bytes; None when unset or invalid (automatic)."""
    raw = os.environ.get('ASFP8_TEXTGEN_CACHE_GIB')
    if raw is None:
        return None
    try:
        gib = float(raw)
    except ValueError:
        return None
    if not math.isfinite(gib):
        return None
    return max(0, int(gib * GIB))


def os_reserve(total):
    """Memory left to macOS and other apps while the cache is held."""
    return max(6 * GIB, int(total * .10))


def allowance(available, total, live, metal_limit, limit=None):
    """Bytes the cache may hold: the system memory that is available now minus the
    OS reserve, Metal's recommended working set, and the user limit when one is set.
    The size estimate is not a cap: a layer cast in two forms needs two entries."""
    room = min(available - os_reserve(total), int(metal_limit * .9) - live)
    if limit is not None:
        room = min(room, limit)
    return max(0, room)


def _converts(module, dtype):
    """Whether this layer's weight is stored in a form the cast has to convert."""
    weight = getattr(module, 'weight', None)
    if weight is None or not getattr(module, 'comfy_cast_weights', False):
        return 0
    try:
        if hasattr(weight, '_qdata') or weight.dtype != dtype or not weight.is_mps:
            return weight.numel() * torch.empty((), dtype=dtype).element_size()
    except (RuntimeError, AttributeError):
        pass
    return 0


def estimate(modules, dtype):
    return sum(_converts(m, dtype) for m in modules)


def _prepare(state, device, dtype):
    """Decide the budget once, at the first conversion of this generation."""
    state['prepared'] = True
    need = estimate(state['model'].modules(), dtype)
    limit = user_limit()
    if limit is not None:
        need = min(need, limit)
    state['need'] = need
    if need <= 0:
        return
    import psutil
    try:
        import comfy.model_management as mm
        keep = [m for m in mm.current_loaded_models if m.model is state['patcher']]
        if keep:    # never ask without naming the encoder that is running
            # ComfyUI's own accounting decides whether another model has to leave.
            mm.free_memory(need, device, keep)
    except Exception as exc:  # accounting is advisory; the guards below still hold
        logging.debug('%s free_memory request failed: %s', TAG, exc)
    vm = psutil.virtual_memory()
    state['trim'] = wants_trim(vm.available, vm.total, need)
    state['budget'] = allowance(vm.available, vm.total,
                                torch.mps.current_allocated_memory(),
                                torch.mps.recommended_max_memory(), limit)


def wants_trim(available, total, need):
    """Whether idle Metal buffers go back to macOS during this generation.

    Converting a whole encoder leaves several GiB of freed scratch in PyTorch's
    allocator, and the released cache lands there too. A Mac with room keeps that
    pool, which is faster; one where holding the cache leaves less than
    max(16 GiB, 15% of RAM) would otherwise swap."""
    mode = os.environ.get('ASFP8_TEXTGEN_TRIM', 'auto')
    if mode in ('0', '1'):
        return mode == '1'
    return available - need < max(16 * GIB, int(total * .15))


def _trim_pool():
    try:
        if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() >= GIB // 2:
            torch.mps.empty_cache()
    except Exception:
        pass


def _revision(t):
    if t is None:
        return None
    version = None if torch.is_inference(t) else t._version
    return id(t), version, str(t.device), t.dtype


def _weight_key(t):
    if t is None:
        return None
    p = getattr(t, '_params', None)
    return (_revision(t), _revision(getattr(t, '_qdata', None)),
            _revision(getattr(p, 'scale', None)),
            getattr(p, 'convrot', None), getattr(p, 'convrot_groupsize', None),
            getattr(p, 'transposed', None))


def _same_storage(a, b):
    try:
        return a is b or (type(a) is torch.Tensor and a.dtype == b.dtype
                          and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr())
    except (RuntimeError, AttributeError, NotImplementedError):
        return False


_foreign = None


def _foreign_scope():
    """A model's own generation cache (Qwen3-VL 4B decode, YuE2) owns its conversions:
    caching them here too would double the memory and hide its hits."""
    global _foreign
    if _foreign is None:
        scopes = []
        for name in ('qwen3vl_decode', 'yue2_fast'):
            try:
                module = __import__(__package__ + '.' + name, fromlist=['_scope'])
                scopes.append(module._scope)
            except Exception:
                pass
        _foreign = tuple(scopes)
    return any(scope.get() is not None for scope in _foreign)


def _cast_cached(original, signature, quantized_type, *args, **kwargs):
    state = _scope.get()
    if state is None or torch.is_grad_enabled():
        return original(*args, **kwargs)
    module = args[0] if args else kwargs.get('s')
    mid = id(module)
    if mid not in state['modules'] or mid in state['skip'] or _foreign_scope():
        return original(*args, **kwargs)
    if (1 <= len(args) <= 2 and tuple(signature.parameters) == _NAMES
            and not kwargs.keys() - set(_NAMES)
            and not any(n in kwargs for n in _NAMES[:len(args)])):
        p = dict(input=None, dtype=None, device=None, bias_dtype=None,
                 offloadable=False, compute_dtype=None, want_requant=False)
        p.update(kwargs)
        p.update(zip(_NAMES, args))
    else:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        p = bound.arguments
    x = p['input']
    device = p['device'] if p['device'] is not None else getattr(x, 'device', None)
    if (device is None or torch.device(device).type != 'mps' or hasattr(module, '_v')
            or getattr(module, 'weight_function', [])
            or getattr(module, 'bias_function', [])
            or getattr(module, 'weight_lowvram_function', None) is not None
            or getattr(module, 'bias_lowvram_function', None) is not None):
        return original(*args, **kwargs)
    dtype = p['dtype'] or getattr(x, 'dtype', None)
    key = (mid, _weight_key(module.weight), _weight_key(module.bias),
           dtype, str(device), p['bias_dtype'] or dtype,
           p['compute_dtype'], p['want_requant'])
    entry = state['cache'].get(key)
    if entry is not None:
        if not state['hits'] and state['trim']:
            _trim_pool()    # conversions are done: drop their scratch buffers
        state['hits'] += 1
        weight, bias = entry[:2]
        return (weight, bias, None) if p['offloadable'] else (weight, bias)
    result = original(*args, **kwargs)
    weight, bias = result[:2]
    if _same_storage(weight, module.weight):
        state['skip'].add(mid)      # nothing was converted: nothing to keep
        return result
    # Linear.forward_comfy_cast_weights performs this same dequantization right
    # after the cast returns; doing it here lets the next token reuse the result.
    if (quantized_type is not None and isinstance(weight, quantized_type)
            and getattr(module, '_full_precision_mm', False)
            and getattr(module, 'out_features', None) is not None):
        weight = weight.dequantize()
        result = (weight, *result[1:])
    if (type(weight) is not torch.Tensor or not weight.is_floating_point()
            or (bias is not None and type(bias) is not torch.Tensor)):
        state['skip'].add(mid)
        return result
    if state['direct'] is not None and textgen_direct.converted(state['direct'], module, weight):
        return result       # the one-token steps read the INT8 weight: no copy to keep
    if not state['prepared']:
        _prepare(state, device, weight.dtype)
    size = weight.numel() * weight.element_size()
    if bias is not None:
        size += bias.numel() * bias.element_size()
    if (state['bytes'] + size > state['budget']
            or torch.mps.current_allocated_memory() + size
            > torch.mps.recommended_max_memory() * .9):
        state['over'] += 1
        state['skip'].add(mid)      # stays uncached for this generation
        if state['direct'] is not None:
            textgen_direct.no_room(state['direct'], module)
        return result
    # A conversion made from weights that already live on the GPU is a fresh
    # tensor nobody else holds, so it is kept as it is. A weight that came through
    # an offload stream sits in a cast buffer that is reused after this lease:
    # that one is copied. The source objects are retained too, so a replaced
    # parameter cannot recycle its identity into a live key within a generation.
    streamed = len(result) > 2 and result[2] is not None and result[2][0] is not None
    if streamed:
        weight_kept = weight.detach().clone()
        bias_kept = None if bias is None else bias.detach().clone()
    else:
        weight_kept = weight.detach() if weight.requires_grad else weight
        bias_kept = None if bias is None else bias.detach()
    sources = (module.weight, module.bias, getattr(module.weight, '_qdata', None),
               getattr(getattr(module.weight, '_params', None), 'scale', None))
    state['cache'][key] = (weight_kept, bias_kept, sources)
    if state['direct'] is not None and bias_kept is None and weight_kept.ndim == 2:
        textgen_direct.adopt(state['direct'], module, weight_kept)
    state['bytes'] += size
    state['misses'] += 1
    if state['trim'] and state['bytes'] - state['trimmed'] >= GIB:
        state['trimmed'] = state['bytes']
        _trim_pool()                # keep conversion scratch from piling up
    return result


def _scale(original, module):
    """RMSNorm's `weight + 1` (Qwen3.5, Gemma): computed once per generation, not per call."""
    state = _scope.get()
    if state is None or not getattr(module, 'add', False):
        return original(module)
    weight = module.weight
    version = None if torch.is_inference(weight) else weight._version
    entry = state['scales'].get(id(module))
    if entry is not None and entry[0] is weight and entry[1] == version:
        return entry[2]
    out = original(module)
    if type(out) is torch.Tensor and not out.requires_grad:
        state['scales'][id(module)] = (weight, version, out)
    return out


def _wrap_cast(original):
    signature = inspect.signature(original)
    try:
        from comfy_kitchen.tensor import QuantizedTensor
    except Exception:
        QuantizedTensor = None

    @functools.wraps(original)
    def cached(*args, **kwargs):
        if _scope.get() is None:
            return original(*args, **kwargs)
        return _cast_cached(original, signature, QuantizedTensor, *args, **kwargs)
    return cached


def _acquire_cast():
    """Hook the cast only while a generation runs; keep foreign hooks intact."""
    import comfy.ops as ops
    global _users, _active_cast
    with _lock:
        if _users == 0:
            _active_cast = _wrap_cast(ops.cast_bias_weight)
            ops.cast_bias_weight = _active_cast
        _users += 1

    def release():
        global _users, _active_cast
        with _lock:
            _users -= 1
            if _users == 0:
                # Never remove another extension's replacement. If it wrapped
                # ours, our pass-through outside a scope remains safe.
                if ops.cast_bias_weight is _active_cast:
                    ops.cast_bias_weight = _active_cast.__wrapped__
                _active_cast = None
    return release


def _direct(state, clip, args, kwargs):
    """Let the one-token steps read the quantized weights (textgen_direct), when that is the better choice.

    Speculative decoding multiplies several rows per step, which is faster with a converted copy: it gets one if
    the copy fits in memory that is free now. If it does not, the weights are read directly and no other model
    has to leave for a copy."""
    if not textgen_direct.enabled():
        return None
    try:
        clip.load_model(args[0] if args else kwargs['tokens'])  # as the generation does next: the weights must be on the GPU
    except Exception:
        return None     # the generation itself reports it
    model = state['model']
    mtp = kwargs.get('mtp', args[10] if len(args) > 10 else True)
    rows = False
    if textgen_direct.speculative(model, mtp):
        rows = textgen_direct.several_rows()
        if rows is None:
            import psutil
            vm = psutil.virtual_memory()
            room = allowance(vm.available, vm.total, torch.mps.current_allocated_memory(),
                             torch.mps.recommended_max_memory(), user_limit())
            rows = room < estimate(model.modules(), torch.bfloat16)
        if not rows:
            return None
    return textgen_direct.attach(model, rows)


@contextlib.contextmanager
def session(model, patcher, direct):
    """Own the prepared weights of one generation by `model`. `direct(state)` may attach textgen_direct."""
    state = dict(modules={id(m) for m in model.modules()}, model=model, patcher=patcher, cache={}, skip=set(),
                 hits=0, misses=0, over=0, bytes=0, budget=0, need=0, prepared=False,
                 trim=False, trimmed=0, scales={}, direct=None)
    token = _scope.set(state)
    release = _acquire_cast()
    try:
        try:
            state['direct'] = direct(state)
        except Exception as exc:
            textgen_direct.disable(exc)
        yield state
    finally:
        if state['direct'] is not None:
            textgen_direct.detach(state['direct'])
        _scope.reset(token)
        release()
        _last_stats.clear()
        _last_stats.update({k: state[k] for k in ('hits', 'misses', 'over', 'bytes', 'budget', 'need')})
        state['cache'].clear()
        state['scales'].clear()
        if state['trim']:
            _trim_pool()
        if state['misses'] or state['over']:
            logging.info('%s prepared weights: %.1f GiB for %d layers, reused %d times%s.',
                         TAG, state['bytes'] / GIB, state['misses'], state['hits'],
                         '' if not state['over'] else
                         ' (%d layers did not fit and converted per token)' % state['over'])


def available():
    """Whether a generation that starts now may own the cache."""
    return _installed and _enabled() and _scope.get() is None and user_limit() != 0


def _generate(original, clip, *args, **kwargs):
    if not _enabled() or _scope.get() is not None or user_limit() == 0:
        return original(clip, *args, **kwargs)
    try:
        patcher = clip.patcher
        model = clip.cond_stage_model
        if torch.device(patcher.load_device).type != 'mps':
            return original(clip, *args, **kwargs)
    except Exception:
        return original(clip, *args, **kwargs)
    with session(model, patcher, lambda state: _direct(state, clip, args, kwargs)):
        return original(clip, *args, **kwargs)


def install():
    global _installed
    if _installed or not torch.backends.mps.is_available():
        return
    try:
        import comfy.ops as ops
        import comfy.sd as sd
    except ImportError:
        return
    if tuple(inspect.signature(ops.cast_bias_weight).parameters) != _NAMES:
        return  # changed core API: keep ComfyUI's own path
    generate = sd.CLIP.generate

    @functools.wraps(generate)
    def generated(self, *args, **kwargs):
        return _generate(generate, self, *args, **kwargs)
    sd.CLIP.generate = generated
    try:
        from comfy.text_encoders import llama
        scale = llama.RMSNorm.scale

        @functools.wraps(scale)
        def scaled(self):
            return _scale(scale, self)
        llama.RMSNorm.scale = scaled
    except (ImportError, AttributeError):
        pass
    _installed = True
