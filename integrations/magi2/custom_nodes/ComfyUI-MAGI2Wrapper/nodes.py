"""ComfyUI bindings. Importing the extension never opens checkpoints or initializes CUDA."""
from __future__ import annotations

from pathlib import Path


_DEFAULTS = {
    "model": "MAGI-2-INT4-ConvRot",
    "text_encoder": "text_encoder",
    "video_decoder": "turbo_vae",
    "audio_decoder": "ear_vae.pyt",
    "vae": "Wan2.2_VAE.pth",
}


def _roots():
    import folder_paths

    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


def _text_roots():
    import folder_paths

    roots = _roots()
    for category in ("text_encoders", "clip"):
        try:
            roots.extend(Path(p) for p in folder_paths.get_folder_paths(category))
        except KeyError:
            pass
    roots.append(Path(folder_paths.models_dir) / "text_encoders")
    return list(dict.fromkeys(roots))


def _models(kind):
    """Match only children of configured roots, including user-installed symlinks."""
    if kind == "text_encoder":
        from .backend.encoders import discover
        return discover(_text_roots())
    result = {}
    for root in _roots():
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if child.name.startswith("."):
                continue
            if kind == "model":
                ok = (child / "model.safetensors.index.json").is_file() and (
                    (child / "audio_latent_stats.safetensors").is_file() or child.name.lower().startswith("magi")
                )
            elif kind == "video_decoder":
                ok = (child / "config.json").is_file() and (child / "model.safetensors").is_file()
            elif kind == "audio_decoder":
                ok = (child.is_file() and child.suffix.lower() == ".pyt") or (
                    child / "pretrained_weight" / "ear_vae_44k.pyt"
                ).is_file()
            elif kind == "vae":
                ok = child.is_file() and child.suffix.lower() == ".pth"
            else:
                raise KeyError(kind)
            if ok:
                result.setdefault(child.name, child)
    return result


def _choices(kind):
    preferred = _DEFAULTS[kind]
    options = sorted(_models(kind), key=lambda s: (s != preferred, s.casefold()))
    if kind == "text_encoder":
        # Old workflows used the literal folder name even on single-quant installs.
        return (list(dict.fromkeys(["auto", *options, preferred])),)
    # Keep examples openable even before the first download.
    return (options or [preferred],)


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    options = _models(kind)
    if kind == "text_encoder" and (name == "auto" or (name == "text_encoder" and name not in options)):
        from .backend.encoders import check_files
        if not options:
            raise FileNotFoundError("Install Qwen3.5-27B in models/magi2 or models/text_encoders. "
                                    "For a smaller model run download.py --text-only --text-encoder q4_k_m.")
        for candidate in sorted(options, key=lambda k: (k != "text_encoder", k.casefold())):
            try:
                check_files(options[candidate])
            except (OSError, ValueError, KeyError):
                continue
            return options[candidate]
        check_files(next(iter(options.values())))
    if name not in options:
        raise FileNotFoundError(
            f"MAGI-2 {kind} {name!r} was not found. Check the files under "
            f"{', '.join(map(str, _roots()))} and refresh the model list."
        )
    return options[name]


def _check_paths(**names):
    try:
        for kind, name in names.items():
            if name is None:
                continue
            path = _path(kind, name)
            if kind == "model":
                from .backend.weights import inspect_checkpoint
                if not (path / "audio_latent_stats.safetensors").is_file():
                    return f"Missing audio_latent_stats.safetensors in {path}"
                inspect_checkpoint(path)
            if kind == "text_encoder":
                from .backend.encoders import check_files
                check_files(path)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return str(error)
    return True


def _check_dimensions(width, height):
    for name, value in (("width", width), ("height", height)):
        if value is not None and (not isinstance(value, int) or value % 16 or not 64 <= value <= 2048):
            return f"MAGI-2 {name} must be a multiple of 16 from 64 to 2048. Got {value}."
    return True


def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    if getattr(device, "type", None) == "cuda":
        import torch
        if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("MAGI-2 requires BF16 support. Use an NVIDIA Ampere or newer GPU.")
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _release_mps(device):
    # Both sampler and decoder hand CPU results to ComfyUI. Return their
    # temporary buffers to macOS. Explicitly retained packed tensors stay live.
    if getattr(device, "type", None) == "mps":
        import torch
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _dimensions():
    return {
        "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16}),
    }


class MAGI2BlockSwap:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = "Automatically fit packed weights and expert batches to the available memory. Set smaller limits to leave more room for other tasks."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts_per_batch": ("INT", {"default": 0, "min": 0, "max": 128,
                "tooltip": "Zero selects the batch size automatically. A positive value caps the number of experts loaded together."}),
            "token_chunk": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32,
                "tooltip": "Zero selects a chunk size automatically. A positive value caps rows processed together."}),
            "prefetch": ("BOOLEAN", {"default": True,
                "tooltip": "Read ahead during GPU work. On Apple silicon this warms the next uncached shard."}),
            "fast_grouped_mm": ("BOOLEAN", {"default": True,
                "tooltip": "Use grouped expert multiplication when supported. Disable to force the PyTorch fallback."}),
        }, "optional": {
            "ram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 512, "step": 1,
                "tooltip": "−1 selects a RAM budget automatically. Zero uses only the OS file cache. Positive values set an upper bound in GiB."}),
            "vram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 256, "step": 1,
                "tooltip": "−1 selects a GPU cache budget automatically. On Apple silicon Metal and RAM caches share one limit. Zero disables the GPU cache."}),
        }}

    def settings(self, experts_per_batch, token_chunk, prefetch, fast_grouped_mm, ram_cache_gb=0, vram_cache_gb=0):
        from .backend.memory import requested_limits

        return (requested_limits(experts_per_batch, token_chunk, prefetch, fast_grouped_mm,
                                 ram_cache_gb, vram_cache_gb),)


class MAGI2ModelLoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Check the selected MAGI-2 transformer shards. Weight data is read on demand by the sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": _choices("model")}, "optional": {
            "swap": ("MAGI2_SWAP",),
            "keep_cache": ("BOOLEAN", {"default": False,
                "tooltip": "Retain the selected RAM and VRAM caches between clips. Only for dedicated machines with spare memory. Clear ComfyUI’s node cache to release them."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _check_paths(model=model)

    def load(self, model, swap=None, keep_cache=False):
        from .backend.weights import inspect_checkpoint
        from .backend.memory import requested_limits

        root = _path("model", model)
        if not (root / "audio_latent_stats.safetensors").is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        swap = swap or requested_limits()
        loaded = (root, swap, inspect_checkpoint(root))
        if keep_cache and (swap.ram_cache_gb or swap.vram_cache_gb):
            from .backend.session import WeightSession
            loaded += (WeightSession(),)
        return (loaded,)


class MAGI2TextEncode:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_TEXT",)
    RETURN_NAMES = ("text",)
    FUNCTION = "encode"
    DESCRIPTION = "Auto finds installed Qwen3.5-27B encoders. Select a folder or GGUF file to override it. Include the action, camera and sound."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder=None):
        return _check_paths(text_encoder=text_encoder)

    def encode(self, text_encoder, prompt):
        from comfy.utils import ProgressBar
        from .backend.text import encode_text, FEATURE_LAYER

        path = _path("text_encoder", text_encoder)
        device, interrupt = _prepare(3)
        bar = ProgressBar(FEATURE_LAYER + 1)
        return (encode_text(path, prompt, device, interrupt=interrupt, progress=bar.update_absolute,
                            roots=_text_roots()),)


class MAGI2EncodeFrame:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Center-crop and encode the first image with the Wan 2.2 VAE. Match the sampler's width and height."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": _choices("vae"), **_dimensions()}}

    @classmethod
    def VALIDATE_INPUTS(cls, vae=None, width=None, height=None):
        dims = _check_dimensions(width, height)
        return _check_paths(vae=vae) if dims is True else dims

    def encode(self, image, vae, width, height):
        from .backend.media import encode_frame

        path = _path("vae", vae)
        device, interrupt = _prepare(4)
        frame = encode_frame(path, image, width, height, device)
        interrupt()
        return (frame,)


class MAGI2Sampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"
    DESCRIPTION = "Generate video and audio latents together. An optional first frame fixes the opening image."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "text": ("MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Clip length rounds up to the nearest supported frame count."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 12.5, "round": 0.1}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {
            "first_frame": ("MAGI2_FRAME",),
            "sampler_name": (["euler", "unipc2_bh2_logsnr", "unipc2_bh2_shifted"], {
                "default": "euler",
                "tooltip": "Euler keeps the original MAGI-2 sampler. Try UniPC2 BH2 LogSNR at 8 steps, or Shifted for the original time grid. Both update video and audio together.",
            }),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and fps not in (12.5, 25.0):
            return "Choose 12.5 or 25 fps."
        return _check_dimensions(width, height)

    def run(self, model, text, width, height, seconds, fps, steps, seed, first_frame=None, sampler_name="euler"):
        from comfy.utils import ProgressBar
        from .backend.sampler import lengths, sample
        from .backend.memory import activation_reserve, plan_clip

        root, swap, files = model[:3]
        session = model[3] if len(model) > 3 else None
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            h, w = first_frame.shape[-2:]
            raise ValueError(f"First frame is {16*w} × {16*h}, sampler is {width} × {height}. "
                             "Use matching dimensions in Encode First Frame and Sampler.")
        t, a = lengths(seconds, fps)
        tokens = t * (height // 16) * (width // 16) + a + len(text)
        device, interrupt = _prepare(activation_reserve(tokens))
        swap = plan_clip(swap, tokens, device, session)
        bar = ProgressBar(40 * steps)
        try:
            video, audio = sample(
                root, swap, text, width, height, seconds, fps, steps, seed, device,
                first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt, files=files, session=session,
                sampler_name=sampler_name,
            )
        finally:
            _release_mps(device)
        return ((video, audio, float(fps), root / "audio_latent_stats.safetensors"),)


class MAGI2Decode:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "decode"
    DESCRIPTION = "Decode video and stereo sound in separate stages. Connect all three outputs to Create Video."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES",),
            "video_decoder": _choices("video_decoder"),
            "audio_decoder": _choices("audio_decoder"),
            "tile_size": ("INT", {"default": 512, "min": 0, "max": 2048, "step": 32,
                "tooltip": "Output tile size in pixels. Smaller tiles save VRAM. Zero starts with a full frame. The decoder retries smaller tiles on GPU memory errors."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, video_decoder=None, audio_decoder=None, tile_size=None):
        if tile_size is not None and (not isinstance(tile_size, int) or tile_size % 16 or tile_size == 16
                                      or not 0 <= tile_size <= 2048):
            return "Choose 0 for full-frame decoding or a multiple of 16 from 32 to 2048."
        return _check_paths(video_decoder=video_decoder, audio_decoder=audio_decoder)

    def decode(self, samples, video_decoder, audio_decoder, tile_size):
        from comfy.utils import ProgressBar
        from .backend.media import decode_audio, decode_video

        video, audio, fps, stats = samples
        video_path = _path("video_decoder", video_decoder)
        audio_path = _path("audio_decoder", audio_decoder)
        device, interrupt = _prepare(4)
        bar = ProgressBar(1)
        try:
            frames = decode_video(video_path, video, fps, device, tile_size=tile_size, interrupt=interrupt,
                                  progress=bar.update_absolute)
            interrupt()
            sound = decode_audio(audio_path, stats, audio, device, interrupt=interrupt)
        finally:
            _release_mps(device)
        bar.update(1)
        # The latent audio grid covers a whole number of 1024-sample windows.
        length = round(len(frames) * sound["sample_rate"] / fps)
        sound["waveform"] = sound["waveform"][..., :length].contiguous()
        return frames, sound, fps


_REGISTRY = [
    (MAGI2BlockSwap, "MAGI-2 Block Swap"),
    (MAGI2ModelLoader, "MAGI-2 Load Model"),
    (MAGI2TextEncode, "MAGI-2 Text Encode"),
    (MAGI2EncodeFrame, "MAGI-2 Encode First Frame"),
    (MAGI2Sampler, "MAGI-2 Sampler"),
    (MAGI2Decode, "MAGI-2 Decode Video and Audio"),
]
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
