"""ComfyUI nodes for the full MAGI-2 audio-video model."""

# ComfyUI imports a package. Test discovery can also inspect this file directly.
if __package__:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
