"""ACE Music Flash: fused language-model step, decoder activation and the generation scope."""
import types

import pytest
import torch

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@requires_mps
def test_delta_kernel_reproduces_the_pytorch_path(monkeypatch):
    pytest.importorskip("comfy.text_encoders.qwen35")
    from _patches import ace_music_fast as ace
    monkeypatch.setattr(ace, "_tested", {})
    assert ace.delta_selftest(torch.device("mps"))
    real = ace.delta_call

    def off(*args):                                          # a slightly different scale must be noticed
        fn, a, kw = real(*args)
        return fn, (*a[:12], a[12] * (1 + 2 ** -18), *a[13:]), kw
    ace._tested.clear()
    monkeypatch.setattr(ace, "delta_call", off)
    assert not ace.delta_selftest(torch.device("mps"))


@requires_mps
@pytest.mark.parametrize("capacity", [300, 1500, 2047, 2048, 4097, 6000])
def test_attention_kernels_reproduce_kitchens_stand_in(monkeypatch, capacity):
    pytest.importorskip("comfy_kitchen.flash_attention")
    pytest.importorskip("comfy.text_encoders.qwen35")
    from _patches import ace_music_fast as ace
    monkeypatch.setattr(ace, "_tested", {})
    with torch.inference_mode():
        assert ace.attention_selftest(torch.device("mps"), capacity)


@requires_mps
def test_attention_selftest_detects_another_lane_count(monkeypatch):
    pytest.importorskip("comfy_kitchen.flash_attention")
    pytest.importorskip("comfy.text_encoders.qwen35")
    from _patches import ace_music_fast as ace
    monkeypatch.setattr(ace, "_tested", {})
    real = ace.attention_calls
    monkeypatch.setattr(ace, "attention_calls", lambda *a, **k: real(*a, lanes=256))
    with torch.inference_mode():
        assert not ace.attention_selftest(torch.device("mps"), 3000)


def test_sum_plan_follows_pytorch():
    from _patches.ace_music_fast import sum_plan
    assert sum_plan(2047) == (1, 2047)
    for cap in (2048, 2500, 4097, 6000, 10240, 65536):
        segments, length = sum_plan(cap)
        assert 1 < segments <= 1024 and (segments - 1) * length < cap <= segments * length and length <= 64


@requires_mps
def test_snake_activation_equals_the_five_operations(monkeypatch):
    decoder = pytest.importorskip("comfy.ldm.ace.music_flash_decoder")
    import inspect
    from _patches import ace_music_fast as ace
    original = inspect.unwrap(decoder.FoldedSnake.forward)
    g = torch.Generator().manual_seed(0)
    for shape, channelwise, layout in (((1, 32, 48, 64), False, torch.channels_last), ((1, 32, 48, 64), False, torch.contiguous_format),
                                       ((1, 128, 77), True, torch.contiguous_format)):
        width = shape[1] if channelwise else shape[3]
        act = decoder.FoldedSnake(width, channelwise)
        act.alpha.copy_(torch.rand(width, generator=g) * 3)
        act.inverse_beta.copy_(torch.rand(width, generator=g) * 2)
        act = act.to("mps", torch.float16)
        x = (torch.randn(shape, generator=g) * 8).to("mps", torch.float16)
        x = x.contiguous(memory_format=layout) if len(shape) == 4 else x
        x[(0,) * (x.ndim - 1)][:4] = torch.tensor([float("inf"), -0.0, 65504.0, 6e-8], dtype=torch.float16)
        with torch.inference_mode():
            calls = []
            want = original(act, x)
            got = ace._snake(lambda *a: calls.append(1), act, x)
        assert not calls and got.stride() == want.stride()
        a, b = want.cpu().contiguous().view(torch.int16), got.cpu().contiguous().view(torch.int16)
        same = (a == b) | (want.cpu().isnan() & got.cpu().isnan())
        assert same.all()


def _fake_stage(monkeypatch, matches):
    """One cache, a step of ComfyUI's that adds 1 to it and a runner that should do the same."""
    from _patches import ace_music_fast as ace
    cache = types.SimpleNamespace(index=5, storage={"key": types.SimpleNamespace(weight=torch.zeros(4))})

    def original(lm, tokens, layers, caches, rotary, buffers):
        cache.storage["key"].weight.add_(1)
        cache.index += 1
        return torch.ones(2, dtype=torch.bfloat16)

    class Runner:
        steps = 0

        def __init__(self, *args):
            pass

        def step(self, tokens, start):
            Runner.steps += 1
            cache.storage["key"].weight.add_(1 if matches else 7)
            return torch.full((2,), 1. if matches else 2., dtype=torch.bfloat16)
    monkeypatch.setattr(ace, "_tested", {})
    monkeypatch.setattr(ace, "Runner", Runner)
    return ace, cache, original, Runner


def test_first_token_is_checked_and_then_fused(monkeypatch):
    ace, cache, original, runner = _fake_stage(monkeypatch, True)
    out = ace._begin(original, None, torch.zeros(1, 1), None, [cache], None, None, 5)
    assert out.eq(1).all() and runner.steps == 1 and cache.index == 6
    assert cache.storage["key"].weight.eq(1).all()           # one step applied, not two
    assert isinstance(cache._asfp8_runner, ace.Runner)


def test_a_mismatch_keeps_comfyui_and_its_state(monkeypatch):
    ace, cache, original, runner = _fake_stage(monkeypatch, False)
    out = ace._begin(original, None, torch.zeros(1, 1), None, [cache], None, None, 5)
    assert out.eq(1).all() and cache.storage["key"].weight.eq(1).all() and cache._asfp8_runner is False
    del cache._asfp8_runner                                  # the next stage does not try again
    ace._begin(original, None, torch.zeros(1, 1), None, [cache], None, None, 6)
    assert runner.steps == 1 and cache._asfp8_runner is False


def test_encode_runs_inside_a_generation_scope(monkeypatch):
    mm = pytest.importorskip("comfy.model_management")
    from _patches import ace_music_fast as ace, textgen_cache
    seen = []
    model = torch.nn.Module()
    model.execution_device = "mps"
    model.lm = types.SimpleNamespace(embed_tokens=types.SimpleNamespace(weight=types.SimpleNamespace(is_mps=True)))
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(textgen_cache, "_installed", True)
    monkeypatch.setattr(ace.direct, "enabled", lambda: False)

    def original(m, tokens):
        seen.append(textgen_cache.active())
        return "out"
    with torch.inference_mode():
        assert ace._encode(original, model, {}) == "out" and seen == [True] and not textgen_cache.active()
        monkeypatch.setenv("ASFP8_ACE_FAST", "0")
        ace._encode(original, model, {})
    assert seen == [True, False]
