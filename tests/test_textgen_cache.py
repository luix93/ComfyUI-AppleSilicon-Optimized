"""Generation-scoped prepared-weight cache shared by every text-generating encoder."""
import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from _patches import flux3_fast
from _patches import textgen_cache as patch

GIB = 2**30


@pytest.fixture
def fake_ops(monkeypatch):
    comfy, ops = ModuleType('comfy'), ModuleType('comfy.ops')
    comfy.ops = ops
    ops.cast_bias_weight = lambda value: value
    monkeypatch.setitem(sys.modules, 'comfy', comfy)
    monkeypatch.setitem(sys.modules, 'comfy.ops', ops)
    monkeypatch.setattr(patch, '_users', 0)
    monkeypatch.setattr(patch, '_active_cast', None)
    return ops


def test_cast_hook_lives_only_while_a_generation_runs(fake_ops):
    original = fake_ops.cast_bias_weight
    release_a = patch._acquire_cast()
    wrapped = fake_ops.cast_bias_weight
    release_b = patch._acquire_cast()
    assert wrapped is not original and fake_ops.cast_bias_weight is wrapped
    assert wrapped('another thread') == 'another thread'     # no scope: pass-through
    release_a()
    assert fake_ops.cast_bias_weight is wrapped
    release_b()
    assert fake_ops.cast_bias_weight is original and patch._users == 0


def test_hook_release_keeps_a_foreign_replacement(fake_ops):
    release = patch._acquire_cast()
    foreign = lambda value: value
    fake_ops.cast_bias_weight = foreign
    release()
    assert fake_ops.cast_bias_weight is foreign


def _setup(monkeypatch, budget=4096, convert=True, stream=None):
    """One layer and a stand-in cast. `convert` False returns the stored weight itself."""
    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: False)
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 0)
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: GIB)
    monkeypatch.setattr(patch, '_foreign_scope', lambda: False)
    module = SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(2, 3), requires_grad=False), bias=None,
                             weight_function=[], bias_function=[])
    state = dict(modules={id(module)}, cache={}, skip=set(), hits=0, misses=0, over=0,
                 bytes=0, budget=budget, need=budget, prepared=True, trim=False, trimmed=0, scales={}, direct=None)
    calls = []

    def cast(s, input=None, dtype=None, device=None, bias_dtype=None,
             offloadable=False, compute_dtype=None, want_requant=False):
        calls.append(s)
        weight = s.weight.detach() * 1 if convert else s.weight
        return (weight, None, (stream, None, None)) if offloadable else (weight, None)

    def invoke(**kw):
        return patch._cast_cached(cast, inspect.signature(cast), None, module,
                                  device=torch.device('mps'), dtype=torch.float32, **kw)
    return module, state, calls, invoke


def _scoped(state):
    return patch._scope.set(state)


def test_a_converted_weight_is_reused_for_later_tokens(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch)
    token = _scoped(state)
    try:
        first = invoke(offloadable=True)
        hit = invoke(offloadable=True)
        assert len(calls) == 1 and hit[0] is first[0]       # same tensor, no second conversion
        assert first[2] == (None, None, None) and hit[2] is None
        assert invoke()[0] is first[0] and len(invoke()) == 2   # legacy two-value form
        assert state['hits'] == 3 and state['misses'] == 1 and state['bytes'] == 24
    finally:
        patch._scope.reset(token)
    invoke()
    assert len(calls) == 2                                  # outside a generation: untouched


def test_a_weight_that_needs_no_conversion_is_never_copied(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch, convert=False)
    token = _scoped(state)
    try:
        for _ in range(3):
            assert invoke(offloadable=True)[0] is module.weight
        assert len(calls) == 3 and not state['cache'] and state['bytes'] == 0
        assert id(module) in state['skip']
    finally:
        patch._scope.reset(token)


def test_a_streamed_conversion_is_copied_out_of_its_cast_buffer(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch, stream=object())
    token = _scoped(state)
    try:
        first = invoke(offloadable=True)
        first[0].fill_(9)                                    # the cast buffer is reused
        hit = invoke(offloadable=True)
        assert hit[0] is not first[0] and torch.equal(hit[0], torch.zeros(2, 3))
    finally:
        patch._scope.reset(token)


def test_changing_the_stored_weight_invalidates_its_entry(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch)
    token = _scoped(state)
    try:
        invoke(); invoke()
        module.weight.add_(1)
        assert torch.equal(invoke()[0], torch.ones(2, 3))
        module.weight._qdata = torch.zeros(2, 3, dtype=torch.int8)
        invoke(); invoke()
        module.weight._qdata.add_(1)
        invoke()
        assert len(calls) == 4
    finally:
        patch._scope.reset(token)


@pytest.mark.parametrize('reason', ['budget', 'metal', 'functions', 'lowvram', 'vbar', 'training', 'foreign', 'cpu'])
def test_layers_outside_the_cache_keep_the_original_cast(monkeypatch, reason):
    module, state, calls, invoke = _setup(monkeypatch, 0 if reason == 'budget' else 4096)
    if reason == 'metal': monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: GIB)
    if reason == 'functions': module.weight_function = [lambda x: x]
    if reason == 'lowvram': module.weight_lowvram_function = object()
    if reason == 'vbar': module._v = object()
    if reason == 'training': monkeypatch.setattr(torch, 'is_grad_enabled', lambda: True)
    if reason == 'foreign': monkeypatch.setattr(patch, '_foreign_scope', lambda: True)
    token = _scoped(state)
    try:
        for _ in range(2):
            if reason == 'cpu':
                patch._cast_cached(lambda s, **kw: calls.append(s) or (s.weight * 1, None),
                                   inspect.signature(lambda s, input=None, dtype=None, device=None, bias_dtype=None,
                                                     offloadable=False, compute_dtype=None, want_requant=False: 0),
                                   None, module, device=torch.device('cpu'), dtype=torch.float32)
            else:
                invoke(offloadable=True)
        assert len(calls) == 2 and not state['cache']
        assert state['over'] == (1 if reason in ('budget', 'metal') else 0)
    finally:
        patch._scope.reset(token)


def test_a_quantized_result_is_dequantized_once(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch)
    module._full_precision_mm = True
    module.out_features = 2
    dequantized = []

    class Quantized:
        def dequantize(self):
            dequantized.append(1)
            return torch.ones(2, 3)

    def cast(s, input=None, dtype=None, device=None, bias_dtype=None,
             offloadable=False, compute_dtype=None, want_requant=False):
        return Quantized(), None, (None, None, None)

    def call():
        return patch._cast_cached(cast, inspect.signature(cast), Quantized, module,
                                  device=torch.device('mps'), dtype=torch.float32, offloadable=True)
    token = _scoped(state)
    try:
        first, hit = call(), call()
        assert torch.equal(first[0], torch.ones(2, 3)) and hit[0] is first[0] and len(dequantized) == 1
    finally:
        patch._scope.reset(token)


def test_the_budget_is_decided_at_the_first_conversion(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch)
    state.update(prepared=False, budget=0)
    seen = []

    def prepare(st, device, dtype):
        seen.append((str(device), dtype))
        st.update(prepared=True, budget=4096)
    monkeypatch.setattr(patch, '_prepare', prepare)
    token = _scoped(state)
    try:
        invoke(); invoke()
        assert seen == [('mps', torch.float32)] and state['misses'] == 1
    finally:
        patch._scope.reset(token)


@pytest.mark.parametrize('ram,available,live,expected', [
    (256, 200, 10, 162.8),      # limited only by Metal's working set
    (48, 28, 10, 22),           # 48 GB Mac, diffusion model unloaded: a 17 GiB cache fits
    (48, 14, 23, 8),            # 48 GB Mac under pressure: what the OS reserve leaves
    (24, 8, 10, 2),             # small Mac: a part
    (16, 3, 9, 0),              # nothing to spare
])
def test_allowance_follows_the_memory_that_is_really_there(ram, available, live, expected):
    got = patch.allowance(available * GIB, ram * GIB, live * GIB, int(ram * GIB * .75))
    assert got == pytest.approx(expected * GIB, abs=GIB // 2)


def test_user_limit(monkeypatch):
    monkeypatch.delenv('ASFP8_TEXTGEN_CACHE_GIB', raising=False)
    assert patch.user_limit() is None
    for raw, expected in [('4', 4 * GIB), ('0', 0), ('-2', 0), ('plenty', None), ('nan', None)]:
        monkeypatch.setenv('ASFP8_TEXTGEN_CACHE_GIB', raw)
        assert patch.user_limit() == expected
    assert patch.allowance(200 * GIB, 256 * GIB, 0, 190 * GIB, limit=4 * GIB) == 4 * GIB


def test_estimate_counts_only_weights_the_cast_converts():
    as_stored = SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16, is_mps=True, numel=lambda: 100),
                                comfy_cast_weights=True)
    other_dtype = SimpleNamespace(weight=SimpleNamespace(dtype=torch.int8, is_mps=True, numel=lambda: 100),
                                  comfy_cast_weights=True)
    quantized = SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16, is_mps=True, numel=lambda: 100, _qdata=1),
                                comfy_cast_weights=True)
    on_cpu = SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16, is_mps=False, numel=lambda: 100),
                             comfy_cast_weights=True)
    plain = SimpleNamespace(weight=SimpleNamespace(dtype=torch.int8, is_mps=True, numel=lambda: 100),
                            comfy_cast_weights=False)
    no_weight = SimpleNamespace()
    assert patch.estimate([as_stored, plain, no_weight], torch.bfloat16) == 0
    assert patch.estimate([other_dtype, quantized, on_cpu], torch.bfloat16) == 600


def test_prepare_asks_comfyui_for_room_and_keeps_the_running_encoder(monkeypatch):
    patcher, other = object(), object()
    loaded = [SimpleNamespace(model=other), SimpleNamespace(model=patcher)]
    asked = []
    mm = ModuleType('comfy.model_management')
    mm.current_loaded_models = loaded
    mm.free_memory = lambda need, device, keep: asked.append((need, str(device), keep))
    comfy = ModuleType('comfy'); comfy.model_management = mm
    monkeypatch.setitem(sys.modules, 'comfy', comfy)
    monkeypatch.setitem(sys.modules, 'comfy.model_management', mm)
    import psutil
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=40 * GIB, total=48 * GIB))
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 10 * GIB)
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 36 * GIB)
    monkeypatch.delenv('ASFP8_TEXTGEN_CACHE_GIB', raising=False)
    layer = SimpleNamespace(weight=SimpleNamespace(dtype=torch.int8, is_mps=True, numel=lambda: 4 * GIB),
                            comfy_cast_weights=True)
    monkeypatch.delenv('ASFP8_TEXTGEN_TRIM', raising=False)
    state = dict(model=SimpleNamespace(modules=lambda: [layer]), patcher=patcher, prepared=False, budget=0, need=0)
    patch._prepare(state, torch.device('mps'), torch.bfloat16)
    assert asked == [(8 * GIB, 'mps', [loaded[1]])]
    assert state['prepared'] and state['need'] == 8 * GIB
    assert state['budget'] == int(36 * GIB * .9) - 10 * GIB        # Metal's limit is the tighter one here
    assert state['trim'] is False                                   # 40 - 8 GiB stays above the 16 GiB floor


def _clip(device='mps'):
    return SimpleNamespace(patcher=SimpleNamespace(load_device=torch.device(device)),
                           cond_stage_model=SimpleNamespace(modules=lambda: []))


def test_generation_scope_is_released_on_failure(monkeypatch, fake_ops):
    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: False)
    monkeypatch.delenv('ASFP8_TEXTGEN_CACHE', raising=False)
    monkeypatch.delenv('ASFP8_TEXTGEN_CACHE_GIB', raising=False)
    original_cast = fake_ops.cast_bias_weight
    states = []

    def interrupted(clip, *a, **kw):
        state = patch._scope.get(); states.append(state)
        assert patch.active() and fake_ops.cast_bias_weight is not original_cast
        state['cache']['key'] = torch.ones(1)
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError, match='interrupted'):
        patch._generate(interrupted, _clip(), 'tokens')
    assert not patch.active() and not states[0]['cache'] and fake_ops.cast_bias_weight is original_cast


@pytest.mark.parametrize('reason', ['cpu', 'disabled', 'zero limit', 'nested', 'training'])
def test_generation_outside_scope_runs_untouched(monkeypatch, fake_ops, reason):
    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: reason == 'training')
    monkeypatch.delenv('ASFP8_TEXTGEN_CACHE', raising=False)
    monkeypatch.delenv('ASFP8_TEXTGEN_CACHE_GIB', raising=False)
    if reason == 'disabled': monkeypatch.setenv('ASFP8_TEXTGEN_CACHE', '0')
    if reason == 'zero limit': monkeypatch.setenv('ASFP8_TEXTGEN_CACHE_GIB', '0')
    outer = {'outer': True}
    token = patch._scope.set(outer) if reason == 'nested' else None
    try:
        seen = []
        result = patch._generate(lambda clip, *a, **kw: seen.append(patch._scope.get()) or 'ids',
                                 _clip('cpu' if reason == 'cpu' else 'mps'), 'tokens')
        assert result == 'ids' and seen == [outer if reason == 'nested' else None]
    finally:
        if token is not None:
            patch._scope.reset(token)


def test_flux3_prompt_cache_stands_down_while_this_one_is_active(monkeypatch):
    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: False)

    class MpsTensor(torch.Tensor):
        @property
        def is_mps(self): return True
    embeds = torch.ones(1).as_subclass(MpsTensor)
    model = SimpleNamespace(model_type='qwen35_9b', mtp=None, model=SimpleNamespace(modules=lambda: []))
    monkeypatch.setattr(flux3_fast, '_budget', lambda prompt=False: 4096)
    monkeypatch.setattr(flux3_fast, '_begin_cast', lambda state: None)
    seen = []
    original = lambda m, *a, **kw: seen.append(flux3_fast._scope.get())
    flux3_fast._generate(original, model, embeds)
    token = patch._scope.set({'active': True})
    try:
        flux3_fast._generate(original, model, embeds)
    finally:
        patch._scope.reset(token)
    assert seen[0] is not None and seen[1] is None


@pytest.mark.parametrize('ram,available,need,mode,expected', [
    (256, 200, 17, None, False),    # room to keep the pool
    (48, 28, 17, None, True),       # holding the cache leaves 11 GiB: give scratch back
    (48, 40, 8, None, False),
    (256, 200, 17, '1', True),
    (48, 28, 17, '0', False),
])
def test_idle_buffers_go_back_to_macos_only_when_memory_is_short(monkeypatch, ram, available, need, mode, expected):
    monkeypatch.delenv('ASFP8_TEXTGEN_TRIM', raising=False)
    if mode is not None:
        monkeypatch.setenv('ASFP8_TEXTGEN_TRIM', mode)
    assert patch.wants_trim(available * GIB, ram * GIB, need * GIB) is expected


def test_conversion_scratch_is_released_every_gib_when_memory_is_short(monkeypatch):
    module, state, calls, invoke = _setup(monkeypatch)
    trims = []
    monkeypatch.setattr(patch, '_trim_pool', lambda: trims.append(state['bytes']))
    monkeypatch.setattr(patch, 'GIB', 16)           # the 24-byte test weight crosses the step
    state['trim'] = True
    token = _scoped(state)
    try:
        invoke()
        assert trims == [24]                        # after the conversion was stored
        invoke()
        assert trims == [24, 24]                    # once more at the first reuse
        invoke()
        assert len(trims) == 2
    finally:
        patch._scope.reset(token)


def test_rmsnorm_scale_is_computed_once_per_generation(monkeypatch):
    calls = []

    def original(module):
        calls.append(module)
        return module.weight + 1.0
    norm = SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(4), requires_grad=False), add=True)
    plain = SimpleNamespace(weight=norm.weight, add=False)
    assert torch.equal(patch._scale(original, norm), torch.ones(4)) and len(calls) == 1     # no generation: untouched
    token = patch._scope.set({'scales': {}})
    try:
        first = patch._scale(original, norm)
        assert patch._scale(original, norm) is first and len(calls) == 2
        norm.weight.add_(1)                                 # a changed weight is recomputed
        assert torch.equal(patch._scale(original, norm), torch.full((4,), 2.0)) and len(calls) == 3
        patch._scale(original, plain); patch._scale(original, plain)
        assert len(calls) == 5                              # norms without the +1 are not cached
    finally:
        patch._scope.reset(token)


def test_defers_to_a_models_own_generation_cache(monkeypatch):
    from contextvars import ContextVar
    mine, other = ContextVar('a', default=None), ContextVar('b', default=None)
    monkeypatch.setattr(patch, '_foreign', (mine, other))
    assert not patch._foreign_scope()
    token = other.set({'active': True})
    try:
        assert patch._foreign_scope()
    finally:
        other.reset(token)
    monkeypatch.setattr(patch, '_foreign', None)
    patch._foreign_scope()
    from _patches import qwen3vl_decode, yue2_fast
    assert qwen3vl_decode._scope in patch._foreign and yue2_fast._scope in patch._foreign
