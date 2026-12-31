"""Say which fast routes stood down, and why.

Most routes check the ComfyUI, Comfy Kitchen or PyTorch source they replace
against the versions they were verified on, and leave that code alone when it
differs. The model then runs at ComfyUI's own speed with the same output, and
until now nothing said so: the November pack on ComfyUI 0.47 ran MOSS with its
whole route off, 1.76x slower, without a line in the log (the likely cause of
GitHub issue #2). Each guard reports here, and startup prints one block naming
the routes that are off.
"""

from __future__ import annotations

import logging

TAG = "[AppleSilicon-Optimized]"
# The release this pack's regression ran on, and the earlier ones whose guarded
# sources its checks still accept.
TESTED_COMFYUI = "0.50.0"
ACCEPTED_COMFYUI = ("0.47.1", "0.48.2", "0.49.1", TESTED_COMFYUI)

_off: dict[str, str] = {}
_reported = False


def stand_down(route: str, reason: str) -> None:
    """Record that `route` keeps ComfyUI's own code because of `reason`."""
    if route in _off:
        return
    _off[route] = reason
    if _reported:
        # A guard evaluated after startup (first use of a model).
        logging.warning("%s %s is off: %s. The model runs at ComfyUI's own speed.",
                        TAG, route, reason)


def off() -> dict[str, str]:
    return dict(_off)


def comfyui_version() -> str | None:
    try:
        import comfyui_version as module
        return str(module.__version__)
    except Exception:
        return None


def lines() -> list[str]:
    """The startup block; empty when every guarded route is on."""
    if not _off:
        return []
    core = comfyui_version()
    where = f"ComfyUI {core}" if core else "this ComfyUI"
    count = len(_off)
    out = [f"{count} fast route{'s are' if count != 1 else ' is'} off on {where}; "
           f"{'they keep' if count != 1 else 'it keeps'} ComfyUI's own code "
           "(same output, stock speed):"]
    out += [f"  {route}: {reason}" for route, reason in _off.items()]
    if core is not None and core not in ACCEPTED_COMFYUI:
        checked = [v for v in ACCEPTED_COMFYUI if v != TESTED_COMFYUI]
        earlier = ", ".join(checked[:-1]) + " and " + checked[-1]
        out.append(f"This release was tested on ComfyUI {TESTED_COMFYUI} ({earlier} also pass "
                   "its source checks). Updating ComfyUI and this pack turns the routes back on.")
    return out


def report(emit=print) -> None:
    """Print the startup block once; later stand-downs log on their own."""
    global _reported
    for line in lines():
        emit(f"{TAG} {line}")
    _reported = True


def _reset_for_tests() -> None:
    global _reported
    _off.clear()
    _reported = False
