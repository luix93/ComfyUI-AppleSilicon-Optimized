"""Queue-time settings, graph caching, and priority of explicit attention choices."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace
import sys

import pytest
import torch

from _patches import attention_backend as backend
from _patches import attention_settings as setting
from _patches import attn_router_mps as router
from _patches import int8_attention_mps as dense
from _patches import minimax_h3_presets as quick


class Model:
    def __init__(self, **options):
        self.model_options = {"transformer_options": options}
        self.attachments = {}

    def clone(self):
        return deepcopy(self)

    def set_attachments(self, key, value):
        self.attachments[key] = value

    def get_attachment(self, key):
        return self.attachments.get(key)


def node(typ, **inputs):
    return {"class_type": typ, "inputs": inputs}


def example():
    return {
        "asfp8_default_0": node("Loader"),
        "b": node("Apply", model=["asfp8_default_0", 1]),
        "c": node("Sampler", model=["b", 0], other=["asfp8_default_0", 1], clip=["asfp8_default_0", 0]),
        "d": node("Other", left=["asfp8_default_0", 2], right=["asfp8_default_0", 1]),
    }


CLASSES = {"Loader": SimpleNamespace(RETURN_TYPES=("CLIP", "MODEL", "MODEL")),
           "Apply": SimpleNamespace(RETURN_TYPES=("MODEL",)),
           "AppleSiliconAttentionBackend": backend.AppleSiliconAttentionBackend}


def test_default_is_queue_local_cache_visible_and_reversible():
    prompt = example()
    assert setting.with_defaults(prompt, False, CLASSES) is prompt
    queued = setting.with_defaults(prompt, True, CLASSES)
    assert len(queued) == len(prompt) + 2
    assert prompt == example()
    c = queued["c"]["inputs"]
    assert c["model"] == ["b", 0] and c["clip"] == ["asfp8_default_0", 0]
    assert c["other"] == queued["b"]["inputs"]["model"] == queued["d"]["inputs"]["right"]
    assert c["other"] != queued["d"]["inputs"]["left"]
    assert queued[c["other"][0]]["inputs"] == {"backend": "dense_metal_auto", "model": ["asfp8_default_0", 1]}
    assert setting.with_defaults(queued, True, CLASSES) == queued
    assert setting.with_defaults(queued, False, CLASSES) == prompt


def test_manual_nodes_survive_requeue_and_unrelated_graphs_stay_valid():
    prompt = {"a": node("Loader"), "b": node("AppleSiliconAttentionBackend", model=["a", 1], backend="dense_metal_auto"),
              "c": node("Sampler", model=["b", 0])}
    assert setting.with_defaults(setting.with_defaults(prompt, True, CLASSES), False, CLASSES) == prompt
    unknown = {"source": node("Other"), "sink": node("Consumer", image=["source", 0])}
    assert setting.with_defaults(unknown, True, CLASSES) == unknown
    for invalid in (None, {}, {"n": None}, {"x": {"class_type": "X"}},
                    {"x": {"class_type": "AppleSiliconAttentionBackend", "_meta": "title"}},
                    {"x": {"class_type": "AppleSiliconAttentionBackend",
                           "_meta": {"apple_silicon_setting": setting.SETTING}}}):
        assert setting.with_defaults(invalid, True, CLASSES) == invalid


def test_native_setting_handles_parallel_users_and_queue_errors(monkeypatch):
    pytest.importorskip("aiohttp")
    monkeypatch.setattr(dense, "supported", lambda: True)
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS=CLASSES))
    handlers = []
    preferences = {"on": True, "off": False, "text": "true"}
    settings = SimpleNamespace(get_settings=lambda req: {setting.SETTING: preferences[req.user]})
    server = SimpleNamespace(user_manager=SimpleNamespace(settings=settings),
                            app=SimpleNamespace(middlewares=[]), add_on_prompt_handler=handlers.append)
    setting.install(server)
    setting.install(server)
    assert len(handlers) == len(server.app.middlewares) == 1

    async def queue(req):
        await asyncio.sleep(0)
        return len(handlers[0]({"prompt": example()})["prompt"])

    async def run():
        schedule, = server.app.middlewares
        values = await asyncio.gather(*(schedule(SimpleNamespace(method="POST", path=path, user=user), queue)
            for path, user in (("/api/prompt", "on"), ("/prompt", "off"), ("/prompt", "on"),
                               ("/prompt", "text"), ("/settings", "on"))))
        assert values == [6, 4, 6, 4, 4]
        async def fail(req):
            raise RuntimeError("cancelled")
        with pytest.raises(RuntimeError):
            await schedule(SimpleNamespace(method="POST", path="/prompt", user="on"), fail)
        assert not setting._enabled.get()
    asyncio.run(run())


def test_workflow_opt_out_preserves_model_fast_paths_and_identity(monkeypatch):
    base = Model(other=1)
    auto = backend.apply_attention_backend(base, backend.BACKEND_INT8_AUTO)
    opts = auto.model_options["transformer_options"]
    monkeypatch.setattr(router, "comfy_training", lambda: False)
    assert router.automatic_int8(opts)
    assert base.model_options["transformer_options"] == {"other": 1}
    plain = backend.apply_attention_backend(auto, backend.BACKEND_STANDARD)
    assert plain.model_options["transformer_options"] == {"other": 1, router.AUTO_INT8_KEY: False}
    assert router.automatic_int8(opts)
    plain = quick.AppleSiliconH3QuickAcceleration().apply(auto, "Off", "Off", "Off")[0]
    assert not router.automatic_int8(plain.model_options["transformer_options"])
    follow = quick.AppleSiliconH3QuickAcceleration().apply(auto, "Off", quick.FOLLOW, "Off")[0]
    assert router.automatic_int8(follow.model_options["transformer_options"])
    unknown = object()
    assert backend.apply_attention_backend(unknown, backend.BACKEND_INT8_AUTO) is unknown
    for options in (None, {"transformer_options": None}):
        unknown = SimpleNamespace(model_options=options, clone=lambda: pytest.fail("foreign MODEL cloned"))
        assert backend.apply_attention_backend(unknown, backend.BACKEND_INT8_AUTO) is unknown


def test_automatic_policy_respects_explicit_backends_masks_tiling_and_training(monkeypatch):
    opts = {router.AUTO_INT8_KEY: True}
    for key in ("torus", "asfp8_h3_sparse", router.DENSE_BACKEND_KEY, "optimized_attention_override"):
        assert not router.automatic_int8({**opts, key: object()})
    monkeypatch.setattr(router, "comfy_training", lambda: True)
    assert not router.automatic_int8(opts)
    monkeypatch.setattr(router, "_installed", True)
    monkeypatch.setattr(router, "_router", lambda *a, **k: k["transformer_options"])
    protected = {**opts, "optimized_attention_override": object(), "other": 1}
    assert router.dense_without_override(None, 1, 2, 3, 4, transformer_options=protected) == {"other": 1}
    assert protected[router.AUTO_INT8_KEY] is True


@pytest.mark.parametrize("kwargs", [
    {"is_causal": True}, {"causal": True}, {"dropout_p": 0.1}, {"mask": torch.tensor(True)},
    {"attn_mask": torch.tensor(True)}, {"attn_precision": torch.float32},
    {"return_lse": True}, {"scale": float("nan")}, {"enable_gqa": True},
])
def test_auto_skips_unsupported_calls(monkeypatch, kwargs):
    monkeypatch.setattr(dense, "eligible", lambda *a: True)
    monkeypatch.setattr(dense, "_compute", lambda *a: pytest.fail("lost attention semantics"))
    t = torch.empty(1, 4096, 128, dtype=torch.bfloat16)
    assert dense.try_auto(t, t, t, 1, **kwargs) is None


@pytest.mark.parametrize("error", [RuntimeError, SyntaxError])
def test_auto_budget_and_failure_do_not_poison_other_shapes(monkeypatch, error):
    from _patches import h3_dense_mps
    q = torch.empty(1, 2, 4096, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(dense, "_auto_failed", set())
    monkeypatch.setattr(dense, "eligible", lambda *a: True)
    monkeypatch.setattr(h3_dense_mps, "workspace_budget", lambda: (1, 1))
    calls = []
    def fail(*args):
        calls.append(True)
        raise error("unavailable")
    monkeypatch.setattr(dense, "_compute", fail)
    assert dense.try_auto(q, q, q, 2, skip_reshape=True) is None
    assert not calls
    monkeypatch.setattr(h3_dense_mps, "workspace_budget", lambda: (2**32, 2**32))
    for _ in range(2):
        assert dense.try_auto(q, q, q, 2, skip_reshape=True) is None
    assert calls == [True] and dense._auto_failed == {(q.dtype, 128)}
    assert dense.scratch_bytes(48, 4096, 4096, 128, 12) < dense.scratch_bytes(48, 4096, 4096)


@pytest.mark.parametrize("length,override,automatic", [
    (4119, None, False), (5143, None, False), (5655, None, True),
    (4119, "4096", True), (6167, "8192", False),
])
def test_moss_keeps_short_tile32_and_consumes_inputs_once(monkeypatch, length, override, automatic):
    from _patches import moss_fast as moss, moss_attention_mps as tile
    from _patches import torch_attention
    monkeypatch.delenv("ASFP8_INT8_ATTN_MIN_TOKENS", raising=False)
    if override is not None:
        monkeypatch.setenv("ASFP8_INT8_ATTN_MIN_TOKENS", override)
    monkeypatch.setenv("ASFP8_ATTN_BACKEND", "pytorch")
    monkeypatch.setenv("ASFP8_MOSS_KITCHEN_INT8", "0")
    monkeypatch.setattr(moss, "_enabled", lambda *_: True)
    monkeypatch.setattr(moss, "_attention_dead", False)
    monkeypatch.setattr(moss, "_bf16", lambda _: True)
    monkeypatch.setattr(moss.torch_mpp_qcache, "_hardware", lambda: True)
    monkeypatch.setattr(router, "comfy_training", lambda: False)
    monkeypatch.setattr(torch_attention, "supports", lambda *a: True)
    monkeypatch.setattr(tile, "selected_mode", lambda: "tile32")
    monkeypatch.setattr(dense, "try_auto", lambda *a, **k: "int8")
    monkeypatch.setattr(moss, "_specialized_attention", lambda *a: "exact")
    # Simulate Comfy's module for tests run without the ComfyUI tree.
    import types
    module = types.ModuleType("comfy.ldm.modules.attention")
    module.attention_pytorch = router._router
    for path in ("comfy", "comfy.ldm", "comfy.ldm.modules"):
        monkeypatch.setitem(sys.modules, path, types.ModuleType(path))
    sys.modules["comfy"].ldm = sys.modules["comfy.ldm"]
    sys.modules["comfy.ldm"].modules = sys.modules["comfy.ldm.modules"]
    sys.modules["comfy.ldm.modules"].attention = module
    monkeypatch.setitem(sys.modules, module.__name__, module)
    t = torch.empty(1, length, 3072, dtype=torch.bfloat16, device="meta")
    consumed = []
    containers = [SimpleNamespace(peek=lambda: t, take=lambda i=i: consumed.append(i)) for i in range(3)]
    result = moss._optimized_attention(router._router, *containers, 24,
                                       transformer_options={router.AUTO_INT8_KEY: True})
    assert result == ("int8" if automatic else "exact")
    assert consumed == ([0, 1, 2] if automatic else [])


def test_native_forecast_recipe_and_downstream_adapter_choice(monkeypatch):
    from _patches.minimax_h3_turbo import ADAPTER_MODE
    class Forecast:
        @classmethod
        def execute(cls, model, **kwargs):
            copy = model.clone()
            copy.model_options["transformer_options"]["forecast_cache"] = kwargs
            return SimpleNamespace(result=(copy,))
    monkeypatch.setitem(sys.modules, "comfy_extras", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_easycache", SimpleNamespace(ForecastCacheNode=Forecast))
    base = Model()
    node = quick.AppleSiliconH3QuickAcceleration()
    model, = node.apply(base, quick.FORECAST, "Off", "Off", adapter_mode="merged")
    assert model.get_attachment(ADAPTER_MODE) == "merged"
    assert not base.attachments and not base.model_options["transformer_options"]
    assert model.model_options["transformer_options"]["forecast_cache"] == dict(
        reuse_threshold=0.20, start_percent=0.15, end_percent=0.90, max_skip=2)
    for cache in ("MotionCache · protected", quick.FORECAST):
        with pytest.raises(ValueError, match="only one"):
            node.apply(model, cache, "Off", "Off")
    with pytest.raises(ValueError, match="Spark"):
        node.apply(base, quick.FORECAST, "Spark Metal · 12.5% experimental", "Off")
    with pytest.raises(ValueError, match="adapter mode"):
        node.apply(base, "Off", "Off", "Off", adapter_mode="unknown")
