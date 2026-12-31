"""MAGI-2 paired solver tests without a checkpoint or GPU."""
import unittest
from unittest.mock import patch

import torch

from backend import sampler
from backend.unipc import UniPC2, timesteps
from backend.weights import Swap


LOGSNR = "unipc2_bh2_logsnr"
SHIFTED = "unipc2_bh2_shifted"


class TimeGridTests(unittest.TestCase):
    def test_shifted_is_native(self):
        for n in (1, 2, 4, 8, 16, 100):
            t = torch.linspace(1., 0., n+1)
            for mode in ("euler", SHIFTED):
                video, audio = timesteps(n, 7., 3., mode)
                self.assertTrue(torch.equal(video, 7*t / (1 + 6*t)))
                self.assertTrue(torch.equal(audio, 3*t / (1 + 2*t)))

    def test_logsnr(self):
        video, audio = timesteps(8, 7., 3., LOGSNR)
        self.assertEqual(video.dtype, torch.float32)
        self.assertEqual(audio.dtype, torch.float64)
        torch.testing.assert_close(video[[0, 1, 4, 7, 8]], torch.tensor([1., 105/106, .875, 7/22, 0.]))
        for grid in (video, audio):
            intervals = torch.logit(grid[1:-1]).diff()
            torch.testing.assert_close(intervals, intervals.mean().expand_as(intervals), atol=4e-6, rtol=0.)
        self.assertEqual(audio[1].item(), 0.9782608183789456)
        with self.assertRaises(ValueError):
            timesteps(8, 7., 3., "unknown")

    def test_short_and_long(self):
        for mode in (SHIFTED, LOGSNR):
            for n in (1, 2, 3, 4, 8, 16, 100):
                for grid in timesteps(n, 7., 3., mode):
                    solver = UniPC2()
                    x = torch.tensor([3.])
                    for s, t in zip(grid, grid[1:]):
                        x = solver.step(x, torch.tensor([2.]), s, t)
                    torch.testing.assert_close(x, torch.ones_like(x))
                    self.assertIsNone(solver.previous)

    def test_reference_trajectory(self):
        # Fixed nonlinear trajectories generated with alisson-anjos/MAGI-2-ComfyUI a79a0ca5.
        finals = {
            LOGSNR: ([.43328506, -1.56032562, 1.58320129], [.45043892, -1.54414213, 1.60271347]),
            SHIFTED: ([.42508143, -1.56286919, 1.56820822], [.44438714, -1.54715323, 1.59340572]),
        }
        for mode, expected in finals.items():
            for grid, target in zip(timesteps(8, 7., 3., mode), expected):
                x = torch.tensor([.625, -1.25, 2.])
                solver = UniPC2()
                for i, (s, t) in enumerate(zip(grid, grid[1:])):
                    x = solver.step(x, x.square()*.075 + (i+1)*.025, s, t)
                torch.testing.assert_close(x, torch.tensor(target), rtol=0., atol=3e-7)


class SamplerTests(unittest.TestCase):
    def replay(self, mode=None, first=None):
        args = {} if mode is None else {"sampler_name": mode}
        with (patch.object(sampler, "Sequence") as seq, patch.object(sampler, "StreamingTransformer") as model):
            model.return_value.cache = None
            seen = []

            def forward(model, video, times, audio, audio_time):
                if first is not None:
                    self.assertTrue(torch.equal(video[:, :1], first))
                    self.assertEqual(float(times[0]), 0.)
                seen.append((float(times[-1]), audio_time))
                return .2*video + audio_time, .3*audio + times[-1]

            seq.return_value.forward.side_effect = forward
            outputs = sampler.sample(None, Swap(fast_grouped_mm=False), torch.zeros(1, 5120), 32, 32, 1., 12.5, 8, 370,
                                     torch.device("cpu"), first_frame=first, **args)
            v, a = timesteps(8, 7., 3., mode or "euler")
            self.assertEqual(seen, list(zip(v[:-1].tolist(), a[:-1].tolist())))
            self.assertEqual(seq.return_value.forward.call_count, 8)
            if first is not None:
                self.assertTrue(torch.equal(outputs[0][:, :1], first))
            return outputs

    def test_legacy_and_new_modes(self):
        legacy = self.replay()
        for a, b in zip(legacy, self.replay("euler")):
            self.assertTrue(torch.equal(a, b))
        for mode in (LOGSNR, SHIFTED):
            for a, b, old in zip(self.replay(mode), self.replay(mode), legacy):
                self.assertTrue(torch.equal(a, b))
                self.assertFalse(torch.equal(a, old))
            self.replay(mode, torch.ones(48, 1, 2, 2))
