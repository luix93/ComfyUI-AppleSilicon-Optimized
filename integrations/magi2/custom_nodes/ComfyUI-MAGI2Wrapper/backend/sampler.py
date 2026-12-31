"""Interruptible MAGI-2 sampling with paired video and audio schedules."""
from contextlib import closing
import hashlib
import logging
import math
import sys
import time
from pathlib import Path

import torch

from . import grouped
from .data_proxy import References, Sequence
from .stream import StreamingTransformer, config
from .unipc import UniPC2, timesteps

log = logging.getLogger(__name__)


def _storage_bytes(path=Path("/proc/self/io")):
    """Bytes fetched from storage by the ComfyUI process, excluding page-cache hits."""
    if sys.platform == "darwin" and path == Path("/proc/self/io"):
        from .apple_memory import disk_read_bytes
        return disk_read_bytes()
    try:
        for line in path.read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.partition(":")[2])
    except (OSError, ValueError):
        pass
    return None


def lengths(seconds, fps):
    if not math.isfinite(seconds) or seconds <= 0 or fps not in (12.5, 25.):
        raise ValueError("Expected positive duration at 12.5 or 25 fps")
    frames = seconds * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(fps == 25)
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    duration = (1 + 4*(video - 1) + tail) / fps
    return video, max(1, math.ceil(duration * 44100 / 1024))


def _noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63)-1))
    return torch.randn((1, *shape), generator=g, device="cpu", dtype=torch.float32)[0].to(device)


@torch.inference_mode()
def sample(root, swap, text, width, height, seconds, fps, steps, seed, device,
           first_frame=None, progress=lambda done, total: None, interrupt=lambda: None, *, files=None, session=None,
           sampler_name="euler"):
    """Joint audio and video denoising with optional clean first-frame conditioning."""
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)
    cfg = config()
    ec = cfg.evaluation_config
    interrupt()
    video = _noise((48, *grid), seed, "base_video", device)
    audio = _noise((a, 64), seed, "base_audio", device)
    seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                   text=text.to(device), refs=References(), device=device)
    vt, at = timesteps(steps, ec.shift, ec.audio_shift, sampler_name)
    if sampler_name != "euler":
        video_solver, audio_solver = UniPC2(), UniPC2()
    log.info("MAGI-2 solver %s, %d steps, video shift %g, audio shift %g",
             sampler_name, steps, ec.shift, ec.audio_shift)
    layers = cfg.arch_config.num_layers
    done = 0

    def advance(count=1):
        nonlocal done
        done += count
        progress(done, steps*layers)

    args = (root, swap, device, advance, interrupt, cfg.arch_config)
    scope = (session.open(*args, files=files) if session is not None
             else closing(StreamingTransformer(*args, files=files)))
    with scope as model:
        if video.device.type == "mps" and hasattr(swap.mps_attention, "for_grid"):
            model.clip_grid = grid
        if swap.mps_reuse is not None and video.device.type == "mps":
            model.clip_reuse = swap.mps_reuse(steps)
        log.info("MAGI-2 sampling %d tokens, %d video latents and %d audio latents", seq.valid, t, a)
        if model.cache and model.cache.frozen:
            log.info("MAGI-2 reusing %.2f GiB of RAM and %.2f GiB of VRAM", *model.cache.used_gib())
        else:
            limits = model.cache.limits_gib() if model.cache else (0, 0)
            log.info("MAGI-2 initial cache limits are %.2f GiB of RAM and %.2f GiB of VRAM", *limits)
        if swap.fast_grouped_mm and video.device.type != "mps":
            if grouped.triton is None:
                reason = "Triton is unavailable"
            elif video.device.type != "cuda" or torch.cuda.get_device_capability(video.device)[0] < 8:
                reason = "fast grouped multiplication requires a CUDA device with compute capability 8.0+"
            elif video.device in grouped._failed_devices:
                reason = "the Triton kernel previously failed on this device"
            else:
                reason = None
            if reason:
                log.warning("MAGI-2 using PyTorch expert projections because %s. Sampling may be slower.", reason)
        for i in range(steps):
            before = _storage_bytes()
            start = time.perf_counter()
            times = vt[i].repeat(t)
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
                times[0] = 0
            v, u = seq.forward(model, video, times, audio, float(at[i]))
            if sampler_name == "euler":
                video.sub_(v * (vt[i] - vt[i+1]).to(device))
                audio.sub_(u * (at[i] - at[i+1]).to(device))
            else:
                video = video_solver.step(video, v, vt[i], vt[i+1])
                audio = audio_solver.step(audio, u, at[i], at[i+1])
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i+1}")
            if i == 0:
                used = model.cache.used_gib() if model.cache else (0, 0)
                log.info("MAGI-2 cached %.2f GiB in RAM and %.2f GiB in VRAM after step 1", *used)
            elapsed = time.perf_counter() - start
            after = _storage_bytes()
            log.info("MAGI-2 step %d/%d in %.1f s", i+1, steps, elapsed)
            if before is not None and after is not None and after >= before and elapsed > 0:
                gb = (after - before) / 1e9
                log.info("ComfyUI read %.2f GB from storage (%.2f GB/s across the step)", gb, gb / elapsed)
        return video.cpu(), audio.cpu()
