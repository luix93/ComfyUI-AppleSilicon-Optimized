"""Read the native ComfyUI user setting at queue time, never in a kernel.

Put the policy on the first MODEL edges of the submitted execution graph. This
gives ComfyUI an ordinary cache key, even with fixed seeds. No workflow edits,
shared model mutation or process-wide attention state are needed.
"""
from contextvars import ContextVar
import logging

from .attention_backend import BACKEND_INT8_AUTO

SETTING = "AppleSilicon.Attention.DenseINT8"
_NODE = "AppleSiliconAttentionBackend"
_MARKER = "apple_silicon_setting"
_enabled = ContextVar("asfp8_request_dense_int8", default=False)


def _link(value):
    return (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
            and type(value[1]) is int and value[1] >= 0)


def with_defaults(prompt, enabled, classes):
    """Add one shared policy node per model source. Re-queues use today's setting."""
    if not isinstance(prompt, dict):
        return prompt
    # History may already contain our queue-only nodes. Leave manual ones alone.
    old = {}
    for key, node in prompt.items():
        if not isinstance(node, dict) or node.get("class_type") != _NODE:
            continue
        meta, inputs = node.get("_meta"), node.get("inputs")
        if (isinstance(meta, dict) and meta.get(_MARKER) == SETTING
                and isinstance(inputs, dict) and inputs.get("backend") == BACKEND_INT8_AUTO
                and _link(inputs.get("model"))):
            old[key] = inputs["model"]
    if not enabled and not old:
        return prompt
    graph = {}
    for key, node in prompt.items():
        if key in old:
            continue
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            return prompt  # let ComfyUI validate malformed input
        inputs = {k: old[v[0]] if _link(v) and v[0] in old and v[1] == 0 else v
                  for k, v in node["inputs"].items()}
        graph[key] = dict(node, inputs=inputs)
    if not enabled:
        return graph

    outputs = {}
    for key, node in graph.items():
        try:
            cls = classes.get(node.get("class_type"))
            outputs[key] = {i for i, t in enumerate(getattr(cls, "RETURN_TYPES", ()))
                            if str(t) == "MODEL"}
        except Exception:
            # Unknown or dynamic custom schemas do not block other models.
            outputs[key] = set()

    def model_edge(value):
        return _link(value) and value[1] in outputs.get(value[0], ())

    sources = {key for key, node in graph.items() if outputs[key]
               and not any(map(model_edge, node["inputs"].values()))}
    inserted = {}
    for node in list(graph.values()):
        for name, value in node["inputs"].items():
            if not model_edge(value) or value[0] not in sources:
                continue
            edge = tuple(value)
            if edge not in inserted:
                key = f"asfp8_default_{len(inserted)}"
                while key in graph:
                    key += "_"
                graph[key] = {"class_type": _NODE,
                              "inputs": {"model": value, "backend": BACKEND_INT8_AUTO},
                              "_meta": {"title": "INT8 Metal Dense Attention", _MARKER: SETTING}}
                inserted[edge] = key
            node["inputs"][name] = [inserted[edge], 0]
    return graph


def _on_prompt(data):
    import nodes
    if isinstance(data, dict) and "prompt" in data:
        data["prompt"] = with_defaults(data["prompt"], _enabled.get(), nodes.NODE_CLASS_MAPPINGS)
    return data


def install(server):
    """Prompt handlers lack request headers. Carry only the resolved user preference."""
    from aiohttp import web
    from . import int8_attention_mps
    if not int8_attention_mps.supported() or getattr(server, "_asfp8_dense_setting", False):
        return

    @web.middleware
    async def setting(request, handler):
        if request.method != "POST" or request.path not in ("/prompt", "/api/prompt"):
            return await handler(request)
        try:
            enabled = server.user_manager.settings.get_settings(request).get(SETTING) is True
        except (OSError, AttributeError, web.HTTPUnauthorized):
            logging.warning("[AppleSilicon] Cannot read attention setting. Using workflow choices.")
            enabled = False
        token = _enabled.set(enabled)
        try:
            return await handler(request)
        finally:
            _enabled.reset(token)

    server.app.middlewares.append(setting)
    server.add_on_prompt_handler(_on_prompt)
    server._asfp8_dense_setting = True
