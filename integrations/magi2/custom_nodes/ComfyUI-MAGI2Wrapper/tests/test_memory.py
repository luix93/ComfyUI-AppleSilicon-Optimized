"""Automatic planning for server workflows imported on smaller GPUs."""
import unittest
from unittest.mock import patch

import torch

from backend.memory import activation_reserve, fit_limits, plan_clip, requested_limits
from backend.session import WeightSession
from backend.weights import Swap, _GIB


class PlanningTests(unittest.TestCase):
    def test_server_workflow_fits_capped_consumer_cards(self):
        big = Swap(128, 4096, True, True, 180, 76)
        for capacity in (5, 8, 12, 16, 24, 32, 48, 96):
            for tokens in (27_500, 62_000, 117_000, 230_000):
                with self.subTest(capacity=capacity, tokens=tokens):
                    result = fit_limits(big, tokens, 60, capacity)
                    self.assertLessEqual(result.vram_cache_gb,
                                         max(0, capacity - activation_reserve(tokens)))
                    self.assertLessEqual(result.ram_cache_gb, 34)
                    if capacity <= 8:
                        self.assertLessEqual(result.experts_per_batch, 8)
                        self.assertLessEqual(result.token_chunk, 256)
                    if capacity <= 12:
                        self.assertFalse(result.vram_cache_gb)
        self.assertEqual(fit_limits(big, 27_500, 214, 96), big)

    def test_new_defaults_and_legacy_zero(self):
        auto = requested_limits()
        room = fit_limits(auto, 27_500, 60, 24)
        self.assertGreater(room.ram_cache_gb, 0)
        self.assertGreater(room.vram_cache_gb, 0)
        manual = requested_limits(4, 128, False, False, 0, 0)
        self.assertEqual(fit_limits(manual, 27_500, 214, 96), manual)
        self.assertEqual(fit_limits(auto, 27_500, 11, 5), Swap(8, 256, True, True, 0, 0))
        self.assertLess(fit_limits(auto, 230_000, 60, 32).vram_cache_gb,
                        fit_limits(auto, 27_500, 60, 32).vram_cache_gb)

    def test_reuse_reserves_room_for_decode(self):
        opts = requested_limits()
        cold = fit_limits(opts, 118_000, 214, 24)
        warm = fit_limits(opts, 118_000, 214, 24, retain=True)
        self.assertEqual(cold.vram_cache_gb - warm.vram_cache_gb, 4)
        self.assertEqual(fit_limits(opts, 118_000, 60, 16, retain=True).vram_cache_gb, 0)

    def test_reader_count_respects_cpu_and_memory_caps(self):
        from backend.weights import readahead_workers
        from unittest.mock import Mock
        with (patch("os.sched_getaffinity", create=True, return_value=set(range(24))) as cpus,
              patch("backend.weights._readahead_capacity", return_value=200 * _GIB) as ram,
              patch("backend.weights._cuda_headroom", return_value=24 * _GIB) as gpu):
            self.assertEqual(readahead_workers("cuda", None), 2)
            gpu.return_value = 90 * _GIB
            self.assertEqual(readahead_workers("cuda", None), 8)
            ram.return_value = 32 * _GIB
            self.assertEqual(readahead_workers("cuda", None), 2)
            gpu.return_value = 15 * _GIB
            cache = Mock()
            cache.used_gib.return_value = (180, 76)
            self.assertEqual(readahead_workers("cuda", cache), 8)
            cpus.return_value = {0, 1}
            self.assertEqual(readahead_workers("cuda", cache), 1)

    def test_device_cap_and_other_processes(self):
        with (patch("backend.memory._available_ram", return_value=11 * _GIB),
              patch("torch.cuda.mem_get_info", return_value=(93*_GIB, 96*_GIB)),
              patch("torch.cuda.memory_reserved", return_value=2*_GIB),
              patch("torch.cuda.memory_allocated", return_value=1*_GIB),
              patch("torch.cuda.get_per_process_memory_fraction", return_value=8/96, create=True)):
            plan = plan_clip(requested_limits(), 61_500, "cuda:0", WeightSession())
            self.assertEqual(plan, Swap(8, 256, True, True, 0, 0))

    def test_loaded_weights_count_once(self):
        from unittest.mock import Mock
        session = Mock()
        session.retained_gib.return_value = (180, 76)
        with (patch("backend.memory._available_ram", return_value=34 * _GIB),
              patch("backend.memory._cuda_headroom", return_value=20 * _GIB)):
            cfg = Swap(128, 4096, True, True, 180, 76)
            self.assertEqual(plan_clip(cfg, 27_500, "cuda:0", session), cfg)
            session.retained_gib.assert_called_once_with(torch.device("cuda:0"))
