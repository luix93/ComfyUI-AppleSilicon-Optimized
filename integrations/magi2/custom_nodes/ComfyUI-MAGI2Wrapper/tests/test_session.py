"""Cross-prompt reuse, isolation and cleanup without downloading a checkpoint."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import torch

from backend import sampler, stream
from backend.session import WeightSession
from backend.weights import Swap


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.safetensors.index.json"
        self.index.touch()
        self.files = [self.root / str(i) for i in range(41)]
        for path in self.files:
            path.touch()
        self.session = WeightSession()
        self.swap = Swap(ram_cache_gb=1)
        self.reader = Mock()
        self.reader.get_tensor.return_value = torch.ones(512, 512)
        for override in (
                patch.object(stream, "safe_open"), patch.object(stream, "_load"),
                patch("backend.weights._host_headroom", return_value=2**30),
                patch("backend.session._host_headroom", return_value=2**30)):
            override.start()
            self.addCleanup(override.stop)

    def opened(self, swap=None, device="cpu"):
        return self.session.open(self.root, swap or self.swap, device, lambda: None,
                                 lambda: None, sampler.config().arch_config, files=self.files)

    def populate(self, model):
        model.cache.get(self.reader, "weight")
        model.cache.frozen = True
        model._disk_plan = [([], 0)] * 40

    def test_reuse_across_distinct_prompts_and_seeds(self):
        seen = []

        def forward(model, video, times, audio, t):
            seen.append((model.cache, model.cache.frozen, model._disk_plan))
            self.populate(model)
            return torch.zeros_like(video), torch.zeros_like(audio)

        with patch.object(sampler, "Sequence") as seq, self.assertLogs(sampler.log, "INFO") as messages:
            seq.return_value.valid = 10
            seq.return_value.forward.side_effect = forward
            for seed in range(2):
                sampler.sample(self.root, self.swap, torch.randn((1, 5120)),
                               64, 64, 0.5, 12.5, 1, seed, "cpu", files=self.files, session=self.session)
        self.assertIn("MAGI-2 reusing", "\n".join(messages.output))
        self.assertIs(seen[0][0], seen[1][0])
        self.assertFalse(seen[0][1])
        self.assertTrue(seen[1][1])
        self.assertEqual(len(seen[1][2]), 40)
        self.reader.get_tensor.assert_called_once_with("weight")

    def test_changed_files_device_or_budget_drop_old_cache(self):
        for change in (self.index, self.files[-1], "device", "swap"):
            with self.subTest(change=change):
                with self.opened() as model:
                    self.populate(model)
                if isinstance(change, Path):
                    change.write_bytes(b"replaced")
                with self.opened(Swap(ram_cache_gb=2) if change == "swap" else self.swap,
                                 "cuda:1" if change == "device" else "cpu") as other:
                    self.assertIsNot(model.cache, other.cache)
                    self.assertIsNone(other._disk_plan)

    def test_non_reentrant_and_cancellation_drops_weights(self):
        with self.opened() as model:
            self.populate(model)
            with self.assertRaisesRegex(RuntimeError, "in use"), self.opened():
                self.fail("concurrent use")
        with self.assertRaises(InterruptedError), self.opened() as second:
            self.assertIs(model.cache, second.cache)
            raise InterruptedError
        with self.opened() as fresh:
            self.assertFalse(fresh.cache.tensors)
            self.assertIsNone(fresh._disk_plan)

    def test_no_reuse_of_incomplete_or_unsafe_cache(self):
        with self.opened() as first:
            self.populate(first)
            first.cache.frozen = False
        with self.opened() as next_model:
            self.assertFalse(next_model.cache.tensors)
            self.populate(next_model)
        with patch("backend.session._host_headroom", return_value=0), self.opened() as fresh:
            self.assertFalse(fresh.cache.tensors)
