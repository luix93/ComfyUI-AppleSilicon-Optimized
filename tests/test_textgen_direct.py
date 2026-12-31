"""textgen_direct / textgen_block: one-token decode from the quantized weights, byte for byte the BF16 path."""
import importlib
from types import SimpleNamespace

import pytest
import torch

if not torch.backends.mps.is_available():
    pytest.skip('MPS only', allow_module_level=True)
pytest.importorskip('comfy_kitchen')

from _patches import textgen_block as block, textgen_cache, textgen_direct as direct

DEVICE = torch.device('mps')
BF = torch.bfloat16
KINDS = [(256, False), (64, False), (16, False), (256, True), (256, direct.W3)]


@pytest.fixture(autouse=True)
def available(monkeypatch):
    """Another test may have left the feature switched off after a provoked error."""
    monkeypatch.setattr(direct, '_dead', False)
    monkeypatch.delenv('ASFP8_TEXTGEN_DIRECT', raising=False)


def bits(t):
    return t.reshape(-1).contiguous().view(torch.int16)


def int8_layer(n, k, group, seed=0):
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8).to(DEVICE)
    scale = (torch.rand((n, 1), generator=g) * 1e-2 + 1e-4).to(DEVICE)
    params = SimpleNamespace(orig_dtype=BF, convrot_groupsize=group, scale=scale, convrot=True)
    module = SimpleNamespace(bias=None, _full_precision_mm=True,
                             weight=SimpleNamespace(_qdata=q, _layout_cls='TensorWiseINT8Layout', _params=params))
    return module, dequantize_int8_convrot_weight(q, scale, group).to(BF)


def reproduced(kind=(256, False), rows=False):
    if not direct.selftest(kind, DEVICE)[int(rows)]:
        pytest.skip('this GPU or PyTorch adds in another order: the original path stays in use')


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('rows', [1, 2, 3, 4, 7, 8, 9, 12, 15, 16])
def test_rounding_noise_matches_linear(kind, rows):
    # every product is the rounding error of a cancelling sum, so a different order cannot pass
    reproduced(kind, rows > 1)
    if rows > 8 and not direct._verified_wide(kind, DEVICE):
        pytest.skip("wide verification declined on this GPU")
    module, weight, g = direct._noise_layer(kind, DEVICE)
    d = direct.learn(module, weight)
    x = torch.randn((1, rows, d.k), generator=g)
    x[..., d.k // 2:] = x[..., :d.k // 2]
    x = x.to(BF).to(DEVICE)
    want = torch.nn.functional.linear(x, weight)
    assert (want != 0).float().mean() > .9
    got = direct.gemv(d, x) if rows == 1 else direct.gemm(d, x)
    assert got.shape == want.shape and torch.equal(bits(got), bits(want))


@pytest.mark.parametrize('n,k,group', [(300, 4096, 256), (700, 1152, 64), (257, 4304, 16), (64, 1040, 16), (5, 2560, 256), (1, 256, 256)])
def test_one_row_shapes(n, k, group):
    reproduced((group, False))
    module, weight = int8_layer(n, k, group)
    d = direct.learn(module, weight)
    assert d is not None and (n, k) == (d.n, d.k)
    for seed in range(4):
        x = torch.randn((1, 1, k), generator=torch.Generator().manual_seed(seed)).to(BF).to(DEVICE)
        assert torch.equal(bits(direct.gemv(d, x)), bits(torch.nn.functional.linear(x, weight)))
        res = torch.randn((1, 1, n), generator=torch.Generator().manual_seed(seed + 9)).to(BF).to(DEVICE)
        assert torch.equal(bits(direct.gemv(d, x, residual=res)), bits(res + torch.nn.functional.linear(x, weight)))


def test_correction_list_is_needed_and_complete():
    reproduced()
    module, weight = int8_layer(2048, 4096, 256)
    d = direct.learn(module, weight)
    assert 0 < d.exceptions < weight.numel() // 200
    # without the list some products must differ, otherwise this test proves nothing about it
    x = torch.randn((1, 1, 4096), generator=torch.Generator().manual_seed(1)).to(BF).to(DEVICE)
    good = direct.gemv(d, x).clone()
    d.off = torch.zeros_like(d.off)
    assert not torch.equal(bits(direct.gemv(d, x)), bits(good))


def test_learning_in_slices_equals_the_whole_matrix():
    reproduced()
    module, weight = int8_layer(70000, 1024, 256)
    a = direct.learn(module, weight)
    b = direct.learn(module, None)
    assert a.exceptions == b.exceptions and torch.equal(a.off, b.off) and torch.equal(a.ex, b.ex)


def test_stale_weight_is_forgotten():
    reproduced()
    module, weight = int8_layer(64, 512, 256)
    assert direct.learn(module, weight) is direct.current(module)
    module.weight._params.scale.mul_(2)
    assert direct.current(module) is None
    direct.learn(module, int8_layer(64, 512, 256)[1] * 2)
    module.weight = int8_layer(64, 512, 256, seed=3)[0].weight
    assert direct.current(module) is None


@pytest.mark.parametrize('four', [False, True, direct.W3])
def test_reloaded_weight_is_recognized_and_never_kept_alive(four):
    import gc
    import weakref
    kind = (256, four)
    reproduced(kind)
    module, weight, _ = direct._noise_layer(kind, DEVICE)
    d = direct.learn(module, weight)
    x = torch.randn((1, 1, d.k), generator=torch.Generator().manual_seed(0)).to(BF).to(DEVICE)
    want = direct.gemv(d, x).clone()
    held = weakref.ref(module.weight._qdata)
    d.release()
    w, p = module.weight, module.weight._params
    names = [n for n in ('scale', 's_channel', 'codebook') if getattr(p, n, None) is not None]
    back = {n: getattr(p, n).cpu() for n in names}
    q = w._qdata.cpu()
    w._qdata = None
    gc.collect()
    assert held() is None                       # the prepared data did not keep the GPU weight
    w._qdata = q.to(DEVICE)
    for n, t in back.items():
        setattr(p, n, t.to(DEVICE))
    again = direct.current(module)
    assert again is d and torch.equal(bits(direct.gemv(d, x)), bits(want))
    changed = q.clone()
    changed[17, 5] += 1
    w._qdata = changed.to(DEVICE)               # one code of one row
    assert direct.current(module) is None


@pytest.mark.parametrize('change', [dict(bias=torch.zeros(1)), dict(_full_precision_mm=False), dict(weight_function=[1]),
                                    dict(weight_lowvram_function=print), dict(pre_quant_scale=torch.ones(1))])
def test_other_layers_are_declined(change):
    module, weight = int8_layer(64, 512, 256)
    assert direct.candidate(module) is not None
    for k, v in change.items():
        setattr(module, k, v)
    assert direct.candidate(module) is None and direct.learn(module, weight) is None


def test_wrong_matrix_is_not_learned():
    module, weight = int8_layer(128, 512, 256)
    assert direct.learn(module, weight * 1.5) is None


@pytest.mark.parametrize('length', [1, 33, 64, 65, 128, 129, 300, 1024, 1025, 2048, 2049, 5000])
def test_attention_rounding_noise(length):
    if not block.attention_reproduced(DEVICE):
        pytest.skip('this GPU or PyTorch adds in another order: ComfyUI attention stays in use')
    from comfy.ldm.modules.attention import attention_basic
    g = torch.Generator().manual_seed(length)
    capacity, half = length + 19, length // 2
    q, k, v = torch.randn((32, 128), generator=g), torch.randn((8, capacity, 128), generator=g), torch.randn((8, capacity, 128), generator=g)
    q[:, 64:], k[..., 64:] = q[:, :64], -k[..., :64]
    if half:
        k[:, half:2 * half], v[:, half:2 * half] = k[:, :half], -v[:, :half]
    q, k, v = (t.to(BF).to(DEVICE) for t in (q, k, v))
    want = attention_basic(q.view(1, 32, 1, 128), k[None, :, :length], v[None, :, :length], 32, mask=None, skip_reshape=True, enable_gqa=True)
    assert torch.equal(bits(block.attention_output(q, k, v, length, 4)), bits(want))


@pytest.mark.parametrize('d', [128, 2048, 2560, 4096, 5120])
def test_rms(d):
    g = torch.Generator().manual_seed(d)
    for _ in range(5):
        x, w = (torch.randn(s, generator=g).to(BF).to(DEVICE) for s in ((1, 1, d), (d,)))
        assert torch.equal(bits(block.rms(x, w, 1e-6)), bits(torch.nn.functional.rms_norm(x, (d,), w, 1e-6)))


# ---- inside ComfyUI's own modules ------------------------------------------------------------------------

@pytest.fixture
def converting_cast():
    """The pack converts quantized weights to BF16 inside ComfyUI's cast (ops_bias_fp8)."""
    import comfy.ops as ops
    from _patches import ops_bias_fp8 as bias
    saved = ops.cast_bias_weight, bias._installed, bias._installed_cast
    if not bias._installed:
        bias.install()
    yield
    ops.cast_bias_weight, bias._installed, bias._installed_cast = saved


def tiny_model(monkeypatch, lm_head=False, layers=2):
    """A small Qwen3-style decoder with INT8 ConvRot layers, built from ComfyUI's own classes."""
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor
    from comfy.text_encoders import llama
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    ops = comfy.ops.mixed_precision_ops({}, BF, full_precision_mm=True)
    from _patches import int8_embedding
    int8_embedding._patch_embedding(comfy.ops, ops.Embedding)
    cfg = llama.Qwen3_8BConfig(vocab_size=512, hidden_size=1024, intermediate_size=1280, num_hidden_layers=layers, lm_head=lm_head)

    class Model(llama.BaseLlama, llama.BaseQwen3, llama.BaseGenerate, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_layers = layers
            self.model = llama.Llama2_(cfg, device='cpu', dtype=BF, ops=ops)

    torch.manual_seed(0)
    model = Model()
    for m in model.modules():
        if isinstance(m, llama.RMSNorm):
            m.weight = torch.nn.Parameter(1 + .1 * torch.randn(m.weight.shape if m.weight is not None else 1).to(BF).to(DEVICE), requires_grad=False)
        elif getattr(m, 'out_features', None) is not None or getattr(m, 'num_embeddings', None) is not None:
            shape = (m.out_features, m.in_features) if hasattr(m, 'out_features') else (m.num_embeddings, m.embedding_dim)
            w = (torch.randn(shape) / shape[1] ** .5).to(BF).to(DEVICE)
            q, p = TensorWiseINT8Layout.quantize(w, per_channel=True, convrot=True, convrot_groupsize=256)
            m.weight = torch.nn.Parameter(QuantizedTensor(q, 'TensorWiseINT8Layout', p), requires_grad=False)
            m.quant_format, m.layout_type = 'int8_tensorwise', 'TensorWiseINT8Layout'
            m.bias, m.comfy_cast_weights, m._full_precision_mm = None, True, True
    return model


class Clip:
    """The parts of comfy.sd.CLIP the generation scope touches."""
    def __init__(self, model):
        self.cond_stage_model, self.patcher = model, SimpleNamespace(load_device=DEVICE)

    def load_model(self, tokens):
        pass

    def generate(self, tokens, mtp=False):
        embeds = torch.randn((1, 150, 1024), generator=torch.Generator().manual_seed(5)).to(BF).to(DEVICE)
        return self.cond_stage_model.generate(embeds, do_sample=False, max_length=60, stop_tokens=[-1])


def run(model, monkeypatch, value):
    monkeypatch.setenv('ASFP8_TEXTGEN_DIRECT', value)
    with torch.inference_mode():
        return textgen_cache._generate(Clip.generate, Clip(model), None)


@pytest.mark.parametrize('lm_head', [False, True])
def test_generation_is_unchanged(converting_cast, monkeypatch, lm_head):
    reproduced()
    model = tiny_model(monkeypatch, lm_head)
    want = run(model, monkeypatch, '0')
    forwards = {name: m.forward for name, m in model.named_modules()}
    got = run(model, monkeypatch, '1')
    assert got == want and len(set(want)) > 5
    assert direct.last_stats['rows'] >= 59 and direct.last_stats['learned'] > 0
    assert textgen_cache._last_stats['misses'] == 0         # nothing was converted to keep
    assert all(m.forward == forwards[name] for name, m in model.named_modules())    # all overrides removed


def test_fused_layers_run(converting_cast, monkeypatch):
    reproduced()
    model = tiny_model(monkeypatch)
    for layer in model.model.layers:
        assert block._eligible_layer(layer, importlib.import_module('comfy.text_encoders.llama'))
    block._verified.clear()
    run(model, monkeypatch, '1')
    assert direct.last_stats['blocks'] > 80 and all(block._verified.values())


def test_a_layer_that_does_not_match_keeps_comfyui(converting_cast, monkeypatch):
    reproduced()
    model = tiny_model(monkeypatch)
    want = run(model, monkeypatch, '0')
    real = block.step
    monkeypatch.setattr(block, 'step', lambda *a, **k: real(*a, **k) + 1)
    block._verified.clear()
    assert run(model, monkeypatch, '1') == want and direct.last_stats['blocks'] == 0
    block._verified.clear()


def test_head_added_on_top_still_runs(converting_cast, monkeypatch):
    # Gemma caps its logits around BaseGenerate.logits; the tied-table shortcut must stay underneath
    reproduced()
    model = tiny_model(monkeypatch)
    calls = []
    base = type(model)

    class Capped(base):
        def logits(self, x):
            calls.append(1)
            y = super().logits(x)
            return torch.where(torch.arange(y.shape[-1], device=y.device) == 7, 100., y)
    model.__class__ = Capped
    assert run(model, monkeypatch, '1') == [7] * 60 and len(calls) == 60


def test_failed_selftest_keeps_the_original_path(converting_cast, monkeypatch):
    model = tiny_model(monkeypatch)
    want = run(model, monkeypatch, '0')
    monkeypatch.setattr(direct, 'selftest', lambda kind, device: (False, False))
    assert run(model, monkeypatch, '1') == want


def test_error_restores_everything(converting_cast, monkeypatch):
    model = tiny_model(monkeypatch)
    monkeypatch.setenv('ASFP8_TEXTGEN_DIRECT', '1')

    def broken(clip, tokens):
        assert 'forward' in clip.cond_stage_model.model.layers[0].self_attn.q_proj.__dict__
        raise RuntimeError('cancelled')
    reproduced()
    with torch.inference_mode(), pytest.raises(RuntimeError, match='cancelled'):
        textgen_cache._generate(broken, Clip(model), None)
    assert not any('forward' in m.__dict__ or 'forward_comfy_cast_weights' in m.__dict__ for m in model.modules())


@torch.inference_mode()
def test_several_rows_only_without_room(converting_cast, monkeypatch):
    reproduced(rows=True)
    model = tiny_model(monkeypatch)
    q = model.model.layers[0].self_attn.q_proj      # 4096 x 1024
    x = torch.randn((1, 4, 1024), generator=torch.Generator().manual_seed(2)).to(BF).to(DEVICE)
    want = q(x)
    for rows in (False, True):
        state = direct.attach(model, rows)
        try:
            direct.learn(q, None)
            assert (id(q) in state['rows_direct']) is rows
            before = state['rows']
            assert torch.equal(bits(q(x)), bits(want)) and state['rows'] == before + int(rows)
            assert direct.converted(state, q, None) is True
            assert direct.converted(state, q, None) is rows      # a second conversion is kept only with a copy in use
        finally:
            direct.detach(state)


def test_speculative_policy(monkeypatch):
    model = tiny_model(monkeypatch)
    seen = []
    monkeypatch.setattr(direct, 'attach', lambda m, rows=False: seen.append(rows))
    monkeypatch.setattr(direct, 'speculative', lambda m, mtp: bool(mtp))
    state = dict(model=model)
    monkeypatch.setattr(textgen_cache, 'allowance', lambda *a: 1 << 50)
    textgen_cache._direct(state, Clip(model), (None,), {'mtp': True})
    assert seen == []                                   # the converted copy fits: it is faster
    monkeypatch.setattr(textgen_cache, 'allowance', lambda *a: 0)
    textgen_cache._direct(state, Clip(model), (None,), {'mtp': True})
    textgen_cache._direct(state, Clip(model), (None,), {'mtp': False})
    monkeypatch.setenv('ASFP8_TEXTGEN_DIRECT_ROWS', '0')
    textgen_cache._direct(state, Clip(model), (None,), {'mtp': True})
    assert seen == [True, False]


def test_bf16_encoder_uses_the_fused_layers(converting_cast, monkeypatch):
    """The same decoder with ordinary BF16 weights: nothing to decode, the layers are fused all the same."""
    reproduced()
    model = tiny_model(monkeypatch)
    for m in model.modules():
        if getattr(m, 'out_features', None) is not None or getattr(m, 'num_embeddings', None) is not None:
            m.weight = torch.nn.Parameter(m.weight.dequantize().to(BF), requires_grad=False)
            m.quant_format = m.layout_type = None
    want = run(model, monkeypatch, '0')
    block._verified.clear()
    assert run(model, monkeypatch, '1') == want and len(set(want)) > 5
    assert direct.last_stats['blocks'] > 80


@pytest.mark.parametrize('n,k', [(300, 4096), (64, 1032), (7, 2560)])
def test_plain_matrix_product(n, k):
    reproduced()
    g = torch.Generator().manual_seed(n)
    w = torch.randn((n, k), generator=g)
    w[:, k // 2:] = -w[:, :k // 2]
    x = torch.randn((1, 1, k), generator=g)
    x[..., k // 2:] = x[..., :k // 2]
    w, x = w.to(BF).to(DEVICE), x.to(BF).to(DEVICE)
    assert torch.equal(bits(direct.gemv(direct.plain(w), x)), bits(torch.nn.functional.linear(x, w)))


def test_force_cast_layers_are_read_too():
    """ComfyUI also multiplies by the converted matrix when a text encoder is loaded with forced casts."""
    module = int8_layer(64, 512, 256)[0]
    module._full_precision_mm = False
    assert direct.candidate(module) is None         # the input would be quantized as well
    module.comfy_force_cast_weights = True
    assert direct.candidate(module) is not None


def test_checked_qwen35_layer_leaves_its_result_in_the_input(monkeypatch):
    """ACE Music Flash ignores the return value and reads the buffer it passed in, also on the step that is verified."""
    from types import SimpleNamespace
    from _patches import textgen_block as block
    norm = SimpleNamespace(scale=lambda: torch.ones(8, dtype=BF, device='mps'), eps=1e-6)
    part = SimpleNamespace(kind=(256, False))

    class Layer:
        layer_type = 'full_attention'
        mlp = SimpleNamespace(gate_proj=SimpleNamespace(in_features=8, out_features=8), up_proj=None, down_proj=None)
        input_layernorm = post_attention_layernorm = norm

        def self_attn(self, x, **kwargs):
            return torch.ones_like(x), None

        def forward(self, x, attention_mask=None, freqs_cis=None, optimized_attention=None, past_key_value=None):
            return x.add_(3), past_key_value
    state, layer, kv = dict(live=True, blocks=0, overrides=[]), Layer(), object()
    monkeypatch.setattr(block, '_verified', {})
    monkeypatch.setattr(block.direct, 'current', lambda m: part)
    monkeypatch.setattr(block, 'rms', lambda x, w, eps: x)
    monkeypatch.setattr(block, 'feed_forward', lambda g, u, d, w, e, x, out=None: x + 2 if out is None else out.copy_(x + 2))
    with torch.inference_mode():
        block._wrap_qwen35(state, layer)
        for step in range(2):                       # the first call compares with ComfyUI's layer, the second is fused
            x = torch.ones((1, 1, 8), dtype=BF, device='mps')
            out, present = layer.forward(x, None, None, None, kv)
            assert x.eq(4).all() and out.eq(4).all() and present is (kv if step == 0 else None)
        assert state['blocks'] == 1

def test_w3_requires_two_complete_planes_and_eight_levels(monkeypatch):
    module, _, _ = direct._noise_layer((256, direct.W3), DEVICE)
    assert direct._kind(direct.candidate(module)) == (256, direct.W3)
    with monkeypatch.context() as local:
        local.setenv('ASFP8_TEXTGEN_W3', '0')
        assert direct.candidate(module) is None
    w = module.weight
    with monkeypatch.context() as local:
        local.setattr(w._params, 'codebook', torch.ones(16, device=DEVICE))
        assert direct.candidate(module) is None
    w._qdata = w._qdata[:, :-32].contiguous()
    assert direct.candidate(module) is None


def test_w3_layout_is_guarded(monkeypatch):
    kind = (256, direct.W3)
    reproduced(kind)
    module, _, _ = direct._noise_layer(kind, DEVICE)
    assert direct._kind(direct.candidate(module)) == kind
    params = module.weight._params
    book = params.codebook
    for wrong in (None, book[:4], book.repeat(2)):
        params.codebook = wrong
        assert direct.candidate(module) is None
    params.codebook = book
    with monkeypatch.context() as mp:
        mp.setenv("ASFP8_TEXTGEN_W3", "0")
        assert direct.candidate(module) is None
    q = module.weight._qdata
    module.weight._qdata = q[:, :-1].contiguous()
    assert direct.candidate(module) is None
    module.weight._qdata = q
    params.mma_packed = True
    assert direct.candidate(module) is None


def test_old_kitchen_declines_unknown_decoders(monkeypatch):
    def missing(*a, **k):
        raise ImportError("decoder not installed")

    monkeypatch.setattr(direct, "_noise_layer", missing)
    monkeypatch.setattr(direct, "_selftests", {})
    assert direct.selftest((256, direct.W3), DEVICE) == (False, False)


@torch.inference_mode()
def test_wide_rows_fall_back_locally(monkeypatch):
    kind = (256, direct.W3)
    reproduced(kind, True)
    module, weight, g = direct._noise_layer(kind, DEVICE)
    d = direct.learn(module, weight)
    state = {"live": True, "rows": 0, "rows_direct": {id(module)}}
    x = torch.randn((1, 17, d.k), generator=g).to(DEVICE, BF)
    assert direct.product(state, module, x) is None
    monkeypatch.setenv("ASFP8_TEXTGEN_M16", "0")
    assert direct.product(state, module, x[:, :16]) is None
    assert direct.product(state, module, x[:, :8]) is not None
    monkeypatch.setenv("ASFP8_TEXTGEN_M16", "1")
    monkeypatch.setattr(direct, "_verified_wide", lambda *args: False)
    assert direct.product(state, module, x[:, :16]) is None
    assert state["rows"] == 1
