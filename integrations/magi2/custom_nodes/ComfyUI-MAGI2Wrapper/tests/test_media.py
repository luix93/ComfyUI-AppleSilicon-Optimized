"""CPU checks for the MAGI-2 media adapters. No model downloads required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file

from backend import ear_vae, media, turbo_vaed, vae2_2


class _WindowStub:
    first = step = 7
    windows = turbo_vaed.TurboDecoder.windows

    def __call__(self, x, first):
        return x.repeat_interleave(4, dim=2)[:, :, 3 if first else 0:]


class _PixelStub:
    first = step = 1

    def windows(self, latent):
        frames = latent[0, :3].repeat_interleave(4, dim=1)[:, 3:]
        frames = F.interpolate(frames, scale_factor=16, mode="nearest")
        yield frames[:, :1]
        if frames.shape[1] > 1:
            yield from frames[:, 1:].split(4, dim=1)


class MediaTests(unittest.TestCase):
    def test_balanced_tiles(self):
        for length in (32, 352, 480, 640, 720, 848, 1280, 2048):
            for limit in (32, 96, 256, 512):
                tiles = list(media._tiles(length, limit))
                cover = torch.zeros(length)
                for sl, mask in tiles:
                    self.assertEqual(sl.start % 16, 0)
                    self.assertLessEqual(len(mask), limit)
                    cover[sl].add_(mask)
                self.assertTrue((cover > 0).all())
        self.assertEqual([len(mask) for _, mask in media._tiles(640, 512)], [384, 384])

    def test_temporal_context_and_padding(self):
        mean, inv_std = (t[:, None, None, None] for t in turbo_vaed.latent_stats())
        for n in (1, 6, 7, 8, 14, 17, 21, 22):
            z = torch.randn(1, 48, n, 2, 2)
            result = torch.cat(list(_WindowStub().windows(z)), dim=1)
            expected = (z[0] / inv_std + mean).repeat_interleave(4, dim=1)[:, 3:]
            torch.testing.assert_close(result, expected)

    @patch.object(turbo_vaed, "load_decoder", return_value=_PixelStub())
    def test_spatial_tiles_and_tail(self, _load):
        video = torch.rand(48, 3, 5, 9) * 2 - 1
        full = media.decode_video(".", video, 12.5, "cpu", tile_size=0)
        events = []
        tiled = media.decode_video(".", video, 25, "cpu", tile_size=64,
                                   progress=lambda done, total: events.append((done, total)))
        # Two rows of three tiles, each with three windows, plus audio.
        self.assertEqual(events, [(n, 19) for n in range(19)])
        self.assertEqual(full.shape, (9, 80, 144, 3))
        self.assertEqual(tiled.shape, (10, 80, 144, 3))
        torch.testing.assert_close(full, tiled[:-1])
        torch.testing.assert_close(tiled[-1], tiled[-2])

    @patch.object(turbo_vaed, "load_decoder", return_value=_PixelStub())
    @patch.object(torch.cuda, "get_device_capability", return_value=(8, 0))
    @patch.object(torch.cuda, "empty_cache")
    def test_progress_on_smaller_tile_retry(self, empty_cache, _capability, _load):
        events = []
        render = media._render

        def simulate(model, video, fps, device, dtype, rows, columns, interrupt, on_window):
            if len(columns) == 1:
                on_window()
                raise torch.cuda.OutOfMemoryError()
            return render(model, video, fps, "cpu", torch.float32, rows, columns, interrupt, on_window)

        with patch.object(media, "_render", side_effect=simulate), self.assertLogs(media.log, "WARNING"):
            media.decode_video(".", torch.randn(48, 2, 8, 16), 25, "cuda", tile_size=256,
                               progress=lambda done, total: events.append((done, total)))
        empty_cache.assert_called_once()
        # One complete window before the retry, then three tiles of two windows.
        self.assertEqual(events, [(0, 3), (1, 3)] + [(n, 8) for n in range(1, 8)])

    def test_turbo_minimal_checkpoint(self):
        config = {
            "decoder_block_out_channels": [2] * 4, "decoder_layers_per_block": [0] * 5,
            "decoder_spatio_temporal_scaling": [False, True, True, True],
            "decoder_spatio_only": [False, True, False, False],
            "decoder_causal": False, "latent_channels": 48, "patch_size": 2,
            "resnet_norm_eps": 1e-6, "decoder_is_dw_conv": [False] * 5,
            "spatial_compression_ratio": 16, "temporal_compression_ratio": 4,
            "first_chunk_size": 2, "step_size": 1, "use_unpatchify": True,
        }
        decoder = turbo_vaed.TurboDecoder(config)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(config))
            save_file(decoder.state_dict(prefix="decoder."), root / "model.safetensors")
            events = []
            out = media.decode_video(root, torch.randn(48, 4, 1, 2), 25, "cpu",
                                     progress=lambda done, total: events.append((done, total)))
        self.assertEqual(events, [(0, 4), (1, 4), (2, 4), (3, 4)])
        self.assertEqual(out.shape, (14, 16, 32, 3))
        self.assertTrue(torch.isfinite(out).all())

    def test_audio_chunks(self):
        class TinyDecoder:
            transformers = nn.Identity()
            decoder = nn.Sequential(nn.Conv1d(64, 2, 7, padding=3), nn.Upsample(scale_factor=1024))

        with torch.no_grad():
            z = torch.randn(1, 33, 64)
            model = TinyDecoder()
            out = ear_vae.AudioDecoder.forward(model, z, chunk=10)
            torch.testing.assert_close(out, model.decoder(z.transpose(1, 2)))

    def test_first_frame_kernel(self):
        # The last temporal kernel slice alone is sufficient on the first frame.
        kernel = torch.randn(4, 3, 3, 3, 3)
        bias = torch.randn(4)
        src = torch.randn(1, 3, 6, 8)
        with patch.object(vae2_2, "FrameEncoder", lambda: nn.Conv2d(3, 4, 3, padding=1)), \
             patch.object(torch, "load", return_value={"weight": kernel, "bias": bias}) as load:
            model = vae2_2.load_encoder("weights.pth", "cpu")
        self.assertTrue(load.call_args.kwargs["weights_only"])
        expected = F.conv3d(F.pad(src[:, :, None], (1, 1, 1, 1, 2, 0)), kernel, bias)
        torch.testing.assert_close(model(src), expected[:, :, 0])


if __name__ == "__main__":
    unittest.main()
