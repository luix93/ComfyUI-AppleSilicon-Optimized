"""Cache budgets, sampler diagnostics and checkpoint path reuse without a GPU."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import sampler, stream
from backend.weights import (
    HostCache,
    ShardWarmer,
    Swap,
    _container_available,
    _host_headroom,
    _split_ranges,
    uncached_file_ranges,
)

GIB = 1024**3


class CacheTest(unittest.TestCase):
    def test_pin_failure_falls_back_to_pageable_transfer_once(self):
        from backend.weights import PinnedStaging

        stage = PinnedStaging()
        groups = ([torch.tensor([[2, 1]], dtype=torch.int8)], [torch.tensor([1.5])])
        stream = Mock()
        with (patch("torch.empty", side_effect=RuntimeError("pin failed")) as allocate,
              patch("torch.cuda.device"), patch("torch.cuda.stream"),
              self.assertLogs("backend.weights", level="WARNING") as messages):
            for _ in range(3):
                copied, ready = stage.stage_to(groups, torch.device("cpu"), stream)
                self.assertIs(ready, stream.record_event.return_value)
                for actual, expected in zip(copied, groups):
                    torch.testing.assert_close(actual[0], expected[0])
        allocate.assert_called_once()
        self.assertEqual(len(messages.output), 1)
        stage.clear()

    def test_pod_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(_container_available(root))
            (root / "memory.max").write_text("max")
            self.assertIsNone(_container_available(root))
            (root / "memory.max").write_text(str(60 * GIB))
            (root / "memory.current").write_text(str(56 * GIB))
            (root / "memory.stat").write_text(f"inactive_file {16 * GIB}\n")
            self.assertEqual(_container_available(root), 20 * GIB)
            (root / "memory.stat").write_text(f"inactive_file {16 * GIB}\nactive_file {10 * GIB}\n")
            self.assertEqual(_container_available(root), 20 * GIB)
            self.assertEqual(_container_available(root, for_readahead=True), 30 * GIB)
        with (patch("psutil.virtual_memory", return_value=Mock(available=384 * GIB)),
              patch("backend.weights._container_available", return_value=20 * GIB)):
            self.assertEqual(_host_headroom(), 12 * GIB)

    def test_host_pressure_leaves_room_for_smaller_gpu_tensors(self):
        cache = HostCache(16)
        cache.device = torch.device("cuda")
        cache.vram_remaining = GIB
        reader = Mock()
        large, small = Mock(nbytes=2 * GIB), Mock(nbytes=GIB // 2)
        reader.get_tensor.side_effect = [large, small, large]
        with patch("psutil.virtual_memory", return_value=Mock(available=9 * GIB)) as info:
            self.assertEqual(cache.limits_gib(), (1, 1))
            self.assertIs(cache.get(reader, "a"), large)
            self.assertFalse(cache.frozen)
            self.assertEqual(cache.remaining, 0)
            self.assertIs(cache.get(reader, "b"), small.to.return_value)
            self.assertIs(cache.get(reader, "b"), small.to.return_value)
            self.assertIs(cache.get(reader, "c"), large)
            self.assertEqual(info.call_count, 2)
        self.assertEqual(cache.used_gib(), (0, 0.5))
        self.assertEqual(cache.vram_remaining, GIB // 2)

    def test_vram_oom_does_not_inflate_cache_usage(self):
        reader = Mock()
        data = Mock(nbytes=GIB)
        data.to.side_effect = torch.cuda.OutOfMemoryError()
        reader.get_tensor.return_value = data
        cache = HostCache(4)
        cache.vram_remaining = 2 * GIB
        with patch("psutil.virtual_memory", return_value=Mock(available=20 * GIB)):
            self.assertIs(cache.get(reader, "a"), data.clone.return_value)
            self.assertEqual(cache.used_gib(), (1, 0))

    def test_optional_storage_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "io"
            self.assertIsNone(sampler._storage_bytes(path))
            path.write_text("rchar: 500\nread_bytes: 0\nwrite_bytes: 1234\n")
            self.assertEqual(sampler._storage_bytes(path), 0)
            path.write_text("read_bytes: 240100000000\n")
            self.assertEqual(sampler._storage_bytes(path), 240100000000)
            path.write_text("read_bytes: unknown\n")
            self.assertIsNone(sampler._storage_bytes(path))

    def test_sampler_reuses_shards_and_reports_once(self):
        files = [Path(f"shard-{i}") for i in range(41)]
        with (patch.object(stream, "inspect_checkpoint") as inspect,
              patch.object(stream, "safe_open"), patch.object(stream, "_load"),
              patch.object(sampler, "Sequence") as seq, patch.object(sampler.grouped, "triton", None),
              patch("psutil.virtual_memory", return_value=Mock(available=12 * GIB)),
              patch.object(sampler, "_storage_bytes", side_effect=[2, 240100000002, None, None]),
              self.assertLogs(sampler.log, level="INFO") as messages):
            seq.return_value.valid = 10

            def forward(model, video, times, audio, t):
                self.assertEqual(model.files, files)
                reader = Mock()
                reader.get_tensor.return_value = Mock(nbytes=GIB // 2)
                model.cache.get(reader, "example")
                return torch.zeros_like(video), torch.zeros_like(audio)

            seq.return_value.forward.side_effect = forward
            sampler.sample("unused", Swap(ram_cache_gb=8), torch.zeros((1, 5120)),
                           64, 64, 0.5, 12.5, 2, 1, "cpu", files=files)
            inspect.assert_not_called()
            self.assertEqual(seq.return_value.forward.call_count, 2)
        lines = "\n".join(messages.output)
        self.assertEqual(lines.count("Triton is unavailable"), 1)
        self.assertEqual(lines.count("ComfyUI read 240.10 GB from storage"), 1)
        self.assertEqual(lines.count("initial cache limits are 4.00 GiB of RAM"), 1)
        self.assertEqual(lines.count("cached 0.50 GiB in RAM and 0.00 GiB in VRAM after step 1"), 1)

    def test_missing_prechecked_shard(self):
        with self.assertRaisesRegex(ValueError, "layer shards"):
            stream.StreamingTransformer("unused", Swap(), "cpu", lambda: None, lambda: None, files=[])

    def test_uncached_file_ranges_skips_cached_tensors(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer.safetensors"
            save_file({
                "block.layers.2.a": torch.zeros((256, 256), dtype=torch.int8),  # 64 KiB
                "block.layers.2.b": torch.ones((512, 256), dtype=torch.int8),   # 128 KiB
            }, path)
            size = path.stat().st_size
            # Uncached returns full file.
            self.assertEqual(uncached_file_ranges(path, None, min_bytes=1024), [(0, size)])
            # Fully cached returns empty (no blind re-reads).
            self.assertEqual(
                uncached_file_ranges(path, {"block.layers.2.a", "block.layers.2.b"}, min_bytes=1024),
                [],
            )
            # Partial boundary shard returns only the uncached tensor range.
            partial = uncached_file_ranges(path, {"block.layers.2.a"}, min_bytes=1024)
            self.assertEqual(len(partial), 1)
            self.assertEqual(partial[0][1] - partial[0][0], 512 * 256)

    def test_shard_warmer_guards_headroom_and_evicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.bin"
            b = Path(tmp) / "b.bin"
            a.write_bytes(b"\x01" * (256 * 1024))
            b.write_bytes(b"\x02" * (256 * 1024))

            # Disabled warmer spawns no pool and never touches files.
            with ShardWarmer(False, min_bytes=1024) as warmer:
                self.assertIsNone(warmer._pool)
                warmer.schedule(a, [(0, a.stat().st_size)])

            # Tight RAM blocks warming completely (zero overrun).
            read_calls = []
            orig_split = _split_ranges

            def spy_split(*args, **kwargs):
                res = orig_split(*args, **kwargs)
                read_calls.append(res)
                return res

            with patch("backend.weights._split_ranges", side_effect=spy_split):
                with ShardWarmer(True, chunk_bytes=16 * 1024, reserve_bytes=1024**3,
                                 min_bytes=1024, available_fn=lambda: 512 * 1024**2) as warmer:
                    warmer.schedule(a, [(0, a.stat().st_size)], current_bytes=0)
                self.assertEqual(read_calls, [])

            # Sufficient RAM warms with 2 workers, chains queued shard, and evicts on finish.
            evicted = []
            with patch("backend.weights.evict_file", side_effect=evicted.append):
                with ShardWarmer(True, workers=2, chunk_bytes=32 * 1024, reserve_bytes=0,
                                 min_bytes=1024, available_fn=lambda: 64 * 1024**2) as warmer:
                    warmer.schedule(a, [(0, a.stat().st_size)], current_bytes=0)
                    warmer.schedule(b, [(0, b.stat().st_size)], current_bytes=a.stat().st_size)
                    warmer.finish_layer(a, evict=True)
                    warmer.finish_layer(b, evict=True)
            self.assertEqual(evicted, [a, b])

            # Budget truncation caps total read bytes to available budget.
            buckets = _split_ranges([(0, 100 * 1024**2)], 2, 40 * 1024**2)
            self.assertEqual(len(buckets), 2)
            self.assertEqual(sum(hi - lo for part in buckets for lo, hi in part), 40 * 1024**2)

    def test_streaming_transformer_skips_cached_shards_on_step_two(self):
        from safetensors.torch import save_file
        from backend.magi2_config import ModelConfig, MoEConfig
        from backend import magi2 as m

        cfg = ModelConfig(
            num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=2,
            text_in_channels=32, intermediate_size=128, mm_layers=[0],
            moe_config=MoEConfig(num_experts=4, top_k=2, num_heads=2, moe_layers=[1],
                                 expert_intermediate_size=32,
                                 shared_expert_intermediate_size=64,
                                 modality_specific_expert_intermediate_size=64),
        )
        model = m.Magi2Transformer(cfg).eval()
        data = model.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = {}
            for i in range(-1, 2):
                keep = {k: v for k, v in data.items() if k.startswith(
                    ("pre_adapter.", "post_adapter.") if i == -1 else f"block.layers.{i}.")}
                file = f"weights-{i+1}.safetensors"
                save_file(keep, root / file)
                index.update(dict.fromkeys(keep, file))
            (root / "model.safetensors.index.json").write_text(
                __import__("json").dumps({"weight_map": index})
            )
            layer0_matrix_bytes = sum(
                v.nbytes for k, v in data.items()
                if k.startswith("block.layers.0.") and v.dtype == torch.bfloat16
            )
            scheduled = []

            class SpyWarmer(ShardWarmer):
                def schedule(self, path, ranges, current_bytes=0):
                    scheduled.append((Path(path).name, bool(ranges), current_bytes))

                def finish_layer(self, path, *, evict=False):
                    pass

            n = 8
            mods = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2])
            args = (torch.randn(n, 64), torch.randn(2, 32), torch.ones(n, 10),
                    mods, torch.randn(n, 16), n)
            layer0_fp32_bytes = sum(
                v.nbytes for k, v in data.items()
                if k.startswith("block.layers.0.") and v.dtype != torch.bfloat16
            )
            with (patch("backend.weights._MIN_CACHE_BYTES", 1024),
                  patch("backend.weights._MIN_WARM_BYTES", layer0_fp32_bytes + 4096),
                  patch("psutil.virtual_memory", return_value=Mock(available=64 * GIB)),
                  patch.object(stream, "supports_readahead", return_value=True),
                  patch.object(stream, "ShardWarmer", SpyWarmer)):
                st = stream.StreamingTransformer(
                    root, Swap(2, 4, True, False, ram_cache_gb=1), "cpu", lambda: None, lambda: None, cfg
                )
                # Cap cache to just fit layer 0's matrices, leaving layer 1 uncached.
                st.cache.remaining = layer0_matrix_bytes
                st(*args)
                self.assertEqual(st._disk_plan[0][0], [])
                self.assertTrue(bool(st._disk_plan[1][0]))
                with (patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda self: True)),
                      patch.object(stream, "run_layer")):
                    scheduled.clear()
                    ctx = m.ForwardContext(mods, n)
                    st._run_layers(torch.zeros((n, st.pre.width), dtype=torch.bfloat16),
                                   torch.zeros((n, 16)), ctx)
                # Layer 0 (cached) must never be scheduled; layer 1 (uncached) is pre-warmed early with current_bytes=0.
                self.assertEqual(scheduled, [("weights-2.safetensors", True, 0)])
                st.close()


if __name__ == "__main__":
    unittest.main()
