"""Offline checks for unified caching, packed weight I/O and Metal math."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from backend import attention, grouped, memory, metal_stream, mps, unpack, weights

G = 1024**3


class PlannerTests(unittest.TestCase):
    def test_video_tiles_account_for_retained_weights(self):
        for system, metal in ((220, 60), (60, 220), (60, 60)):
            with (
                patch.object(memory, "_available_ram", return_value=system * G),
                patch.object(memory, "_metal_headroom", return_value=metal * G),
            ):
                self.assertEqual(memory.mps_decode_size(848, 480, 848, 65), 848)
                self.assertEqual(memory.mps_decode_size(1280, 720, 512, 65), 512)
                tile = memory.mps_decode_size(1280, 720, 1280, 65)
                self.assertGreaterEqual(tile, 512)
                self.assertLess(tile, 720)
                self.assertEqual(tile % 16, 0)
        with (
            patch.object(memory, "_available_ram", return_value=210 * G),
            patch.object(memory, "_metal_headroom", return_value=210 * G),
        ):
            self.assertEqual(memory.mps_decode_size(1280, 720, 1280, 65), 1280)

    def test_full_frame_reclaim_limits(self):
        tested = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"

        def plan(system, metal, *, version=tested, size=896, frames=65, width=896):
            with (
                patch.object(memory, "_available_ram", return_value=system * G),
                patch.object(memory, "_metal_headroom", return_value=metal * G),
                patch.object(torch.version, "git_version", version),
            ):
                return memory.mps_decode_plan(width, 512, size, frames)

        for system, metal in ((39, 200), (200, 39), (41, 41)):
            self.assertEqual(plan(system, metal), (896, True))
        self.assertEqual(plan(80, 80), (896, False))
        self.assertEqual(plan(41, 41, size=448), (448, False))
        with (
            patch.object(memory, "_available_ram", return_value=41 * G),
            patch.object(memory, "_metal_headroom", return_value=41 * G),
            patch.object(torch.version, "git_version", tested),
        ):
            self.assertLess(memory.mps_decode_size(896, 512, 896, 65), 896)
        for tile, release in (
            plan(40, 38), plan(38, 40), plan(41, 41, version="other"),
            plan(41, 41, width=880), plan(41, 41, frames=129),
        ):
            self.assertLess(tile, 880)
            self.assertEqual(tile % 16, 0)
            self.assertFalse(release)

    def test_decoder_uses_selected_reclamation_policy(self):
        from backend import media, turbo_vaed

        with (
            patch.object(turbo_vaed, "load_decoder") as model,
            patch.object(memory, "mps_decode_plan", return_value=(896, True)),
            patch.object(media, "_render", return_value=7) as render,
        ):
            video = torch.empty(48, 17, 32, 56)
            self.assertEqual(media.decode_video(".", video, 12.5, "mps", tile_size=0), 7)
            self.assertIs(model.return_value.reclaim_mps, True)
            self.assertEqual(len(render.call_args.args[6]), 1)

    def test_decoder_retries_only_metal_oom(self):
        from backend import media, turbo_vaed

        with (
            patch.object(turbo_vaed, "load_decoder"),
            patch.object(memory, "mps_decode_plan", return_value=(256, True)),
            patch.object(torch.mps, "empty_cache") as empty,
            patch.object(
                media, "_render", side_effect=[RuntimeError("MPS backend out of memory"), 7]
            ) as render,
        ):
            video = torch.empty(48, 2, 8, 16)
            self.assertEqual(media.decode_video(".", video, 12.5, "mps"), 7)
            empty.assert_called_once()
            self.assertIs(render.call_args_list[1].args[0].reclaim_mps, False)
            self.assertEqual(len(render.call_args_list[1].args[6]), 3)
            render.side_effect = RuntimeError("bad video")
            with self.assertRaisesRegex(RuntimeError, "bad video"):
                media.decode_video(".", video, 12.5, "mps")
            empty.assert_called_once()

    def test_independent_int8_projection_budget(self):
        from dataclasses import replace

        swap = memory.requested_limits(64, 8192, ram=0, vram=156)
        self.assertEqual(memory.fit_mps_limits(swap, 30865, 220, 216).mps_projection_rows, 0)
        requested = replace(swap, mps_linear=object())
        plan = memory.fit_mps_limits(requested, 30865, 220, 216)
        self.assertEqual((plan.token_chunk, plan.mps_projection_rows), (2048, 8192))
        for n, available, metal in [(61552, 220, 216), (30865, 144, 216), (30865, 220, 180)]:
            self.assertEqual(memory.fit_mps_limits(requested, n, available, metal).mps_projection_rows, 0)
        small = replace(requested, token_chunk=1024)
        plan = memory.fit_mps_limits(small, 30865, 220, 216)
        self.assertEqual((plan.token_chunk, plan.mps_projection_rows), (1024, 0))
        with self.assertRaises(ValueError):
            replace(requested, mps_projection_rows=8193)

    def test_one_unified_budget(self):
        for available in (4, 12, 24, 48, 96, 164, 220):
            for metal in (8, 24, 100, 215):
                config = memory.fit_mps_limits(memory.requested_limits(), 27500, available, metal)
                self.assertLessEqual(config.vram_cache_gb, max(0, metal - 14))
                self.assertLessEqual(config.ram_cache_gb + config.vram_cache_gb, max(0, available - 20))
                self.assertLessEqual(config.experts_per_batch, 64)
                self.assertLessEqual(config.token_chunk, 2048)
        manual = memory.requested_limits(12, 768, False, False, 0, 0)
        self.assertEqual(memory.fit_mps_limits(manual, 27500, 221, 215), manual)
        capped = memory.requested_limits(ram=13, vram=91)
        self.assertEqual(memory.fit_mps_limits(capped, 27500, 221, 215).ram_cache_gb, 13)
        normal = memory.fit_mps_limits(capped, 27500, 221, 215, free_gib=107)
        self.assertEqual(normal.ram_cache_gb, 0)
        self.assertLess(normal.vram_cache_gb, 91)
        auto = memory.requested_limits(ram=0)
        for free in (0, 40, 100, 160, 220):
            budget = memory.fit_mps_limits(auto, 27500, 220, 215, free_gib=free, direct=True)
            self.assertLessEqual(budget.vram_cache_gb, 162)
            self.assertLessEqual(budget.vram_cache_gb, free + 0.7 * (220 - free) - 34)

    def test_spread_fixed_residents(self):
        B = metal_stream.Bank
        pairs = [(B(f"d{i}", 0, 2 * G, ()), B(f"g{i}", 2 * G, 4 * G, ())) for i in range(36)]
        self.assertEqual(metal_stream.resident_keys([], G), set())
        for gib in range(231):
            keep = metal_stream.resident_keys(pairs, gib * G)
            used = [sum(b.size for b in pair if b.key in keep) for pair in pairs]
            self.assertEqual(sum(used), min(216, gib // 2 * 2) * G)
            self.assertLessEqual(max(used) - min(used), 2 * G)
            self.assertEqual(keep, metal_stream.resident_keys(pairs, gib * G))

    def test_reclaimable_down_only_and_capped(self):
        B = metal_stream.Bank
        pairs = [(B(f"d{i}", 0, 2 * G, ()), B(f"g{i}", 2 * G, 4 * G, ())) for i in range(36)]
        self.assertEqual(metal_stream.reclaimable_keys([], set(), 8), set())
        keep = {"d0", "d10", "d35"}
        for size in (-3, 0, 1, 2, 7, 8, 15, 16, 21, 22, 23, 200):
            eligible = metal_stream.reclaimable_keys(pairs, keep, size)
            self.assertEqual(len(eligible), min(11, max(0, size // 2)))
            self.assertFalse(eligible & keep)
            self.assertTrue(all(k.startswith("d") for k in eligible))
        keep.update(f"d{i}" for i in range(35))
        self.assertEqual(metal_stream.reclaimable_keys(pairs, keep, 16), set())

    def test_reclaimable_cap_on_cold_and_warm_jobs(self):
        for free, retained, limit in ((31, 160, 0), (40, 120, 16), (210, 0, 16),
                                     (220, 0, 22), (54, 159, 22)):
            with patch.object(metal_stream, "vm_stats", return_value=(free * G, 0, 0)):
                self.assertEqual(metal_stream.file_cache_limit(retained * G), limit)
                self.assertEqual(metal_stream.file_cache_limit(retained * G, "500"), limit)
                self.assertEqual(metal_stream.file_cache_limit(retained * G, "0"), 0)
                self.assertEqual(metal_stream.file_cache_limit(retained * G, "8"), min(8, limit))
        with patch.object(metal_stream, "vm_stats", return_value=None):
            self.assertEqual(metal_stream.file_cache_limit(0), 0)

    def test_reclaimable_disabled_before_retiring_weights(self):
        for low in (None, (28 * G, 0, 0), (40 * G, G // 2 + 1, 0), (52 * G, 0, 1)):
            plenty = (60 * G, 0, 0)
            with patch.object(metal_stream, "vm_stats", side_effect=[plenty, low, plenty]):
                monitor = metal_stream.PressureMonitor()
                self.assertTrue(monitor.allow_file_cache)
                monitor.trim(None, [])
                self.assertFalse(monitor.allow_file_cache)
                monitor.trim(None, [])
                self.assertFalse(monitor.allow_file_cache)

    def test_file_cache_reduces_only_after_three_consecutive_low_hit_passes(self):
        B = metal_stream.Bank
        layers = [(B(f"d{i}", 0, 2 * G, ()), B(f"g{i}", 2 * G, 4 * G, ())) for i in range(36)]
        candidates = metal_stream.reclaimable_keys(layers, set(), 22)
        with patch.object(metal_stream, "vm_stats", return_value=(40 * G, 0, 0)):
            guard = metal_stream.PressureMonitor()
            guard.auto_cache = True
            for hit in (8, 12, 16, 20, 11, 12):
                guard.observe_reads(68 * G, 100 * G, (168 - hit) * G)
                self.assertEqual(guard.file_ranges(candidates, layers), candidates)
            self.assertEqual(guard.weak_passes, 2)
            guard.observe_reads(68 * G, 0, 54 * G)
            limited = guard.file_ranges(candidates, layers)
            self.assertEqual(len(limited), 8)
            self.assertTrue(limited < candidates)
            guard.observe_reads(68 * G, 0, 46 * G)
            self.assertEqual(guard.file_ranges(candidates, layers), limited)
            # A different prompt may start with the unchanged warm set.
            second = metal_stream.PressureMonitor()
            self.assertEqual(second.file_ranges(candidates, layers), candidates)
            guard.allow_file_cache = False
            self.assertFalse(guard.file_ranges(candidates, layers))

    def test_file_cache_invalid_samples_and_explicit_limit(self):
        with patch.object(metal_stream, "vm_stats", return_value=(40 * G, 0, 0)):
            guard = metal_stream.PressureMonitor()
            guard.auto_cache = True
            for invalid in ((None, 42), (10, None), (43, 42), (0, 70 * G)):
                guard.observe_reads(68 * G, 0, 58 * G)
                self.assertEqual(guard.weak_passes, 1)
                guard.observe_reads(68 * G, *invalid)
                self.assertEqual(guard.weak_passes, 0)
            with patch.dict("os.environ", {"MAGI2_MAC_FILE_CACHE_GIB": "22"}):
                fixed = metal_stream.PressureMonitor()
                self.assertFalse(fixed.auto_cache)
                for _ in range(5):
                    fixed.observe_reads(68 * G, 0, 62 * G)
                self.assertEqual(fixed.weak_passes, 0)

    def test_retained_cache_needs_no_second_allocation(self):
        from unittest.mock import Mock

        session = Mock()
        session.retained_gib.return_value = (0, 115.53)
        previous = weights.Swap(64, 2048, True, True, 0, 116)
        session.retained_limits.return_value = previous
        with (
            patch("backend.memory._available_ram", return_value=60 * G),
            patch("backend.apple_memory.vm_stats", return_value=(G, 0, 0)),
            patch("torch.mps.recommended_max_memory", return_value=243 * G),
            patch("torch.mps.driver_allocated_memory", return_value=150 * G),
        ):
            self.assertEqual(
                memory.plan_clip(memory.requested_limits(ram=0), 27000, "mps", session), previous
            )
            smaller = memory.plan_clip(memory.requested_limits(ram=0, vram=96), 27000, "mps", session)
            self.assertLessEqual(smaller.vram_cache_gb, 96)

    def test_non_apple_devices_use_the_default_loader(self):
        self.assertIsNone(metal_stream.MetalStream.create([], None))
        self.assertIsNone(metal_stream.MetalStream.create([], weights.HostCache(1, device="cpu")))

    def test_clip_lookahead_and_bound(self):
        B = metal_stream.Bank
        down = [(n, [B(f"d{n}", 0, 2 * G, ())]) for n in range(9)]
        with patch.object(metal_stream, "vm_stats", return_value=(40 * G, 0, 0)):
            self.assertEqual(metal_stream._ahead(down, True, True), 2)
            self.assertEqual(metal_stream._ahead(down, False, True), 1)
            self.assertEqual(metal_stream._ahead(down, True, False), 1)
            self.assertEqual(metal_stream._ahead(down[:2], True, True), 1)
            large = down + [(9, [B("gate", 0, 4 * G, ())])]
            self.assertEqual(metal_stream._ahead(large, True, True), 1)
            self.assertEqual(metal_stream._ahead(down + [(9, [])], True, True), 1)
            self.assertEqual(sum(metal_stream._scratch_plan(down, set(), 3).values()), 6 * G)
        for low in (None, (33 * G, 0, 0)):
            with patch.object(metal_stream, "vm_stats", return_value=low):
                self.assertEqual(metal_stream._ahead(down, True, True), 1)

    def test_staging_is_bounded_even_for_uneven_residency(self):
        B = metal_stream.Bank
        layers = [(i, [B(f"d{i}", 0, 2 * G, ()), B(f"g{i}", 2 * G, 4 * G, ())]) for i in range(36)]
        for gib in range(0, 217, 2):
            keep = metal_stream.resident_keys([p for _, p in layers], gib * G)
            plan = metal_stream._scratch_plan(layers, keep)
            self.assertLessEqual(sum(plan.values()), 12 * G)
            if gib >= 144:
                self.assertLessEqual(sum(plan.values()), 4 * G)

    def test_memory_pressure_retires_only_completed_layers(self):
        B = metal_stream.Bank
        pairs = [(B(f"d{i}", 0, 2 * G, ()), B(f"g{i}", 2 * G, 4 * G, ())) for i in range(6)]
        cache = weights.HostCache(0)
        cache.tensors = {b.key: object() for pair in pairs for b in pair}
        cache.vram_used = 36 * G
        stats = [(200 * G, 0, 0), (50 * G, 2 * G, 0), (52 * G, 2 * G, 0), (30 * G, 2 * G, G)]
        with (
            patch.object(metal_stream, "vm_stats", side_effect=stats),
            patch.object(torch.mps, "synchronize"),
            patch.object(torch.mps, "empty_cache"),
        ):
            guard = metal_stream.PressureMonitor()
            guard.trim(cache, pairs[:2])
            self.assertTrue(cache.frozen)
            self.assertEqual(cache.vram_used, 24 * G)
            self.assertEqual(set(cache.tensors), {b.key for pair in pairs[2:] for b in pair})
            guard.trim(cache, pairs[:4])
            self.assertEqual(cache.vram_used, 24 * G)
            with self.assertRaises(MemoryError):
                guard.trim(cache, pairs)

    def test_interruption_forgets_reused_cache(self):
        B = metal_stream.Bank
        banks = [(B("d", 0, 16, (16,)), B("g", 16, 32, (32,)))]
        cache = weights.HostCache(1)
        cache.tensors = {"d": torch.ones(16), "g": torch.ones(32)}
        cache.frozen = True
        stream = metal_stream.MetalStream(["unused"], banks, set(cache.tensors))
        with patch.object(metal_stream, "vm_stats", return_value=None):
            layers = stream.layers(cache, lambda: None)
            self.assertEqual(next(layers)[0], 0)
            layers.close()
        self.assertFalse(cache.tensors)
        self.assertEqual(cache.used_gib(), (0, 0))

    @unittest.skipUnless(metal_stream.sys.platform == "darwin", "macOS only")
    def test_unaligned_short_and_cancelled_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture"
            data = bytes(range(256)) * 321
            path.write_bytes(data)
            buf = bytearray(61448)
            done = threading.Event()
            metal_stream._read(path, 773, memoryview(buf), done)
            self.assertEqual(buf, data[773 : 773 + len(buf)])
            metal_stream._read(path, 57, memoryview(buf), done, True)
            self.assertEqual(buf, data[57 : 57 + len(buf)])
            with self.assertRaises(EOFError):
                metal_stream._read(path, len(data) - 2, memoryview(buf), done)
            old = buf[:]
            done.set()
            metal_stream._read(path, 0, memoryview(buf), done)
            self.assertEqual(buf, old)


@unittest.skipUnless(torch.backends.mps.is_available(), "needs Metal")
class MetalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(127)

    @torch.inference_mode()
    def test_int4_all_nibbles_and_offset(self):
        for cols in (256, 1024, 3072):
            q = torch.arange(8 * cols, dtype=torch.int32).reshape(2, 4, cols).to(torch.int8)
            scales = torch.rand(2, 4, dtype=torch.float32)
            args = [v.to("mps")[1:] for v in (q, scales)]
            actual = unpack.fast_unpack("convrot_w4a4", args)
            ref = weights.unpack("convrot_w4a4", (q[1:], scales[1:]))
            self.assertTrue(torch.equal(actual.cpu().view(torch.int16), ref.view(torch.int16)))
            self.assertIsNone(unpack.fast_unpack("convrot_w4a4", (args[0], args[1][:, 1:])))
            self.assertIsNone(unpack.fast_unpack("convrot_w4a4", (args[0][..., ::2], args[1])))

    @torch.inference_mode()
    def test_prompt_decode_bytes(self):
        import gguf

        for kind, size, count in (
            ("Q4_K", 144, 256),
            ("Q5_K", 176, 256),
            ("Q6_K", 210, 256),
            ("Q8_0", 34, 32),
        ):
            packed = torch.randint(0, 256, (257, size), dtype=torch.uint8)
            if kind == "Q6_K":
                packed[:, -2:] = torch.tensor([201, 49], dtype=torch.uint8)
            else:
                packed[:, :2] = torch.tensor([138, 50], dtype=torch.uint8)
                if kind != "Q8_0":
                    packed[:, 2:4] = torch.tensor([115, 63], dtype=torch.uint8)
            ref = gguf.dequantize(packed.numpy(), gguf.GGMLQuantizationType[kind])
            # A nonzero destination offset exercises the chunked fallback path.
            out = torch.empty(258, count, dtype=torch.bfloat16, device="mps")[1:]
            self.assertTrue(mps.gguf_into(packed.to("mps"), kind, out))
            self.assertTrue(torch.equal(out.cpu(), torch.from_numpy(ref).bfloat16()), kind)
            self.assertFalse(mps.gguf_into(packed.to("mps")[1:], kind, out))

    @torch.inference_mode()
    def test_optional_attention_is_local_and_honors_valid_prefix(self):
        events = []

        def custom(q, k, v, sinks):
            events.append((len(q), len(k), len(v), sinks.dtype))
            return torch.ones_like(q)

        config = weights.Swap(mps_attention=custom)
        planned = memory.fit_mps_limits(config, 2048, 205, 200)
        self.assertIs(planned.mps_attention, custom)
        self.assertIsNone(weights.Swap().mps_attention)
        q = torch.zeros(71, 8, 128, dtype=torch.bfloat16, device="mps")
        sinks = q.new_zeros(8)
        result = attention.attention_with_sinks(q, q[:, :2], q[:, :2], sinks, 63, mps_attention=custom)
        self.assertTrue(result[:63].eq(1).all().item())
        self.assertTrue(result[63:].eq(0).all().item())
        base = attention.attention_with_sinks(q, q[:, :2], q[:, :2], sinks, 63)
        self.assertTrue(base.eq(0).all().item())
        self.assertEqual(events, [(63, 63, 63, torch.float32)])

    @torch.inference_mode()
    def test_optional_expert_dispatch_preserves_activation_and_rows(self):
        from types import SimpleNamespace

        from backend import stream

        calls = []

        def prepare(q, scale):
            calls.append(tuple(q.shape))
            return mps.unpack_int4(q, scale)

        def project(inputs, weight, groups):
            calls.append(groups.counts)
            return stream.grouped_mm(inputs, weight, groups)

        device = torch.device("mps")
        x = torch.randn(13, 512, device=device, dtype=torch.bfloat16)
        order = torch.arange(len(x), device=device)
        matrix = SimpleNamespace(rotated=True, fmt="convrot_w4a4")

        def weights_for(rows, cols):
            q = torch.randint(-128, 128, (3, rows, cols // 2), dtype=torch.int8, device=device)
            scale = torch.full((3, rows), 0.02, device=device)
            return [q, scale]

        args = (
            x,
            order,
            None,
            0,
            len(x),
            [5, 0, 8],
            weights_for(2048, 512),
            weights_for(512, 1024),
            matrix,
            matrix,
        )
        ref, got = torch.empty_like(x), torch.empty_like(x)
        config = weights.Swap(fast_grouped_mm=True, mps_experts=(prepare, project))
        planned = memory.fit_mps_limits(config, 2048, 205, 200)
        self.assertIs(planned.mps_experts, config.mps_experts)
        stream._run_expert_batch(*args, weights.Swap(fast_grouped_mm=True), 2048, ref, gather=True)
        self.assertFalse(calls)
        stream._run_expert_batch(*args, planned, 2048, got, gather=True)
        self.assertEqual(calls, [(3, 2048, 256), (3, 512, 512), (5, 0, 8), (5, 0, 8)])
        self.assertTrue(torch.equal(ref, got))

    @torch.inference_mode()
    def test_gqa_sink_valid_and_padding(self):
        rows, live, h, k, d = 137, 131, 8, 2, 128
        q, key, v = [torch.randn(rows, heads, d).bfloat16() for heads in (h, k, k)]
        sinks = torch.linspace(-5.0, 9.0, h)
        ref = attention.attention_with_sinks(q, key, v, sinks, live)
        got = attention.attention_with_sinks(*(x.to("mps") for x in (q, key, v, sinks)), live).cpu()
        self.assertTrue(torch.equal(got[live:], torch.zeros_like(got[live:])))
        self.assertLess((ref.float() - got.float()).norm() / ref.float().norm(), 0.012)
        empty = attention.attention_with_sinks(*(x.to("mps") for x in (q, key, v, sinks)), 0)
        self.assertEqual(int(empty.cpu().count_nonzero()), 0)

    @torch.inference_mode()
    def test_grouped_empty_groups_and_strides(self):
        counts = [0, 5, 121, 0, 49, 0]
        x = torch.randn(sum(counts), 64, dtype=torch.bfloat16, device="mps")
        w = torch.randn(len(counts), 128, 64, dtype=x.dtype, device=x.device)
        ref = grouped.grouped_mm(x, w, counts, fast=False).cpu().float()
        got = grouped.grouped_mm(x, w, counts, fast=True).cpu().float()
        self.assertLess((got - ref).norm() / ref.norm(), 0.01)

    @torch.inference_mode()
    def test_identity_rows_and_normalized_rope(self):
        from backend import magi2

        device = torch.device("mps")
        modality = torch.tensor([0, 0, 1, 1, 2], device=device)
        self.assertTrue(magi2.ForwardContext(modality, 5).identity_order)
        self.assertFalse(magi2.ForwardContext(modality.flip(0), 5).identity_order)
        torch.manual_seed(8714)
        for n, rotary in (
            (1, 96),
            (17, 96),
            (63, 96),
            (64, 96),
            (253, 96),
            (1, 128),
            (17, 128),
            (253, 128),
        ):
            raw = torch.randn(n, 10240, device=device, dtype=torch.bfloat16)
            raw[0].zero_()
            scale = torch.randn(2, 128, device=device)
            theta = torch.randn(n, rotary // 2, device=device)
            c = torch.cat((theta.sin(), theta.cos()), dim=-1)
            q = raw.new_empty(n + 1, 64, 128)[1:]
            k = raw.new_empty(n + 1, 8, 128)[1:]
            self.assertTrue(mps.qk_rope(raw, scale[0], scale[1], c, q, k))
            for idx, (src, out) in enumerate(
                zip(raw.split((8192, 1024, 1024), dim=-1)[:2], (q, k), strict=True)
            ):
                norm = magi2.rms_norm(src.reshape(n, -1, 128), scale[idx], [n], 1e-6, torch.float32)
                self.assertTrue(
                    torch.equal(magi2.apply_rope(norm, c).view(torch.int16), out.view(torch.int16))
                )
            self.assertFalse(mps.qk_rope(raw, scale[0], scale[1], c[:, :64], q, k))

    @torch.inference_mode()
    def test_rms_rows_match_pytorch_word_for_word(self):
        from backend import magi2

        torch.manual_seed(2599)
        for width, n in [
            (6144, 1),
            (6144, 177),
            (6144, 512),
            (6144, 2048),
            (24576, 17),
            (24576, 511),
            (24576, 513),
            (24576, 2048),
        ]:
            x = torch.randn(n + 1, width, dtype=torch.bfloat16, device="mps")[1:]
            x[0, ::5] = 0.0
            x[0, 1::5] = -0.0
            for idx in (0, 2):
                weight = torch.randn(3 * width, device=x.device) if width == 6144 else None
                dtype = x.dtype if weight is not None else torch.float32
                bits = torch.int16 if weight is not None else torch.int32
                sizes = [n if kind == idx else 0 for kind in range(3)]
                ref = magi2.rms_norm(x, weight, sizes, 1e-6, dtype)
                val = magi2.rms_norm(x, weight, sizes, 1e-6, dtype, fast=True)
                self.assertTrue(torch.equal(ref.view(bits), val.view(bits)))
            self.assertIsNone(mps.rms_rows(x[:, :256], None, torch.float32))
        # A mixed chunk must not select the weight for only one modality.
        q = torch.randn(13, 6144, device="mps", dtype=torch.bfloat16)
        w = torch.randn(3 * 6144, device=q.device)
        args = q, w, [9, 3, 1], 1e-6, q.dtype
        self.assertTrue(torch.equal(magi2.rms_norm(*args), magi2.rms_norm(*args, fast=True)))

    @torch.inference_mode()
    def test_moment_selection_and_fallback(self):
        from unittest.mock import patch

        torch.manual_seed(8991)
        for n, d in ((513, 24576), (513, 6144), (1792, 24576), (8192, 6144)):
            x = torch.randn(n + 1, d, dtype=torch.bfloat16, device="mps")[1:]
            x[0].zero_()
            x[1::7, 3::19] *= 32
            w = torch.randn(d, device="mps") if d == 6144 else None
            dtype = torch.float32 if w is None else torch.bfloat16
            bits = torch.int32 if w is None else torch.int16
            with patch.object(mps, "_MATCH_MOMENTS", False):
                expected = mps.rms_rows(x, w, dtype)
            actual = mps.rms_rows(x, w, dtype)
            self.assertTrue(torch.equal(actual.view(bits), expected.view(bits)))
            del actual, expected, x

    @torch.inference_mode()
    def test_sinkhorn4_sums_and_fallbacks(self):
        from backend import magi2

        torch.manual_seed(1771)
        ref = magi2.HyperConnection(4, 4, 1)
        x = torch.randn(15361, 4, 4, device="mps", dtype=torch.float32)
        m = torch.softmax(x * 8.0, dim=-1) + 1e-12
        if mps._MATCH_MOMENTS:
            for n in (4096, 4097, 15361):
                expected = ref.normalize_residual(m[:n])
                actual = mps.sinkhorn4(m[:n], 20, 1e-12)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
        self.assertIsNone(mps.sinkhorn4(m[:4095], 20, 1e-12))
        self.assertIsNone(mps.sinkhorn4(m.transpose(-2, -1), 20, 1e-12))
        self.assertIsNone(mps.sinkhorn4(m, 19, 1e-12))
        self.assertIsNone(mps.sinkhorn4(m, 20, 1e-9))
        self.assertIsNone(mps.sinkhorn4(m.bfloat16(), 20, 1e-12))

    @torch.inference_mode()
    def test_gate_rounding_and_full_attention_buffer(self):
        torch.manual_seed(197009)
        for n in (1, 177, 224, 2048, 8192):
            q = torch.randn(n + 1, 64, 128, dtype=torch.bfloat16, device="mps")[1:]
            g = torch.randn(n, 64, device="mps").sigmoid()
            g[0, :3] = torch.tensor([0.0, 1.0, 0.5], device="mps")
            expected = q.float().mul_(g[:, :, None]).flatten(1).bfloat16()
            actual = mps.apply_attention_gate(q, g)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
            self.assertIsNone(mps.apply_attention_gate(q[:, :8], g))
            del expected, actual
        q = q[:32]
        args = (q, q[:, :8], q[:, :8], q.new_zeros(64), len(q))
        dest = q.clone()
        direct = attention.attention_with_sinks(*args, mps_attention=lambda *a: dest)
        self.assertIs(direct, dest)
        repeated = attention.attention_with_sinks(*args, mps_attention=lambda *a: a[0])
        self.assertTrue(torch.equal(q, repeated))
        self.assertNotEqual(repeated.untyped_storage().data_ptr(), q.untyped_storage().data_ptr())

    @torch.inference_mode()
    def test_mix_real_width_offset_and_tail(self):
        from backend.magi2 import HyperConnection

        torch.manual_seed(7306)
        for rows in (1, 17, 177, 224, 2048):
            streams = torch.randn(rows + 1, 4, 6144, device="mps", dtype=torch.bfloat16)[1:]
            coeff = torch.randn(rows, 4, device="mps").sigmoid().to(streams.dtype)
            mixed = mps.mix_input(streams, coeff)
            original = torch.einsum("tn,tnc->tc", coeff.float(), streams.float()).to(streams.dtype)
            self.assertTrue(torch.equal(mixed, original))
            matrix = torch.randn(rows, 4, 4, device="mps").softmax(-1).to(streams.dtype)
            output = HyperConnection.post(streams, mixed, coeff, matrix)
            self.assertTrue(mps.finish_residual(streams, mixed, coeff, matrix))
            self.assertTrue(torch.equal(output, streams))
            self.assertIsNone(mps.mix_input(streams[:, :, :512].contiguous(), coeff))

    @torch.inference_mode()
    def test_residual_batched_norm_and_fused_update(self):
        from types import SimpleNamespace

        from backend.magi2 import HyperConnection

        model = HyperConnection(4, 512, 1).to("mps")
        model.proj.weight.normal_(0, 0.06)
        model.bias.normal_(0, 1.0)
        x = torch.randn(255, 4, 512, dtype=torch.bfloat16, device="mps")[1:]
        y = torch.randn(255, 512, dtype=x.dtype, device=x.device)[1:]
        for rows in (1, 23, 127):
            reference = []
            raw = []
            for block in x.split(rows):
                group = SimpleNamespace(sizes=[len(block)])
                scale, res, original = model.pre(block, group)
                post, mat, mixed = model.pre(block, group, defer=True)
                self.assertTrue(torch.equal(original, mixed))
                self.assertTrue(torch.equal(post, scale))
                reference.append(res)
                raw.append(mat)
            norm = model.normalize_residual(torch.cat(raw)).to(x.dtype)
            self.assertTrue(torch.equal(norm, torch.cat(reference)))
            scale = torch.randn(len(x), 4, device=x.device, dtype=x.dtype)
            ref = model.post(x, y, scale, norm)
            result = x.clone()
            self.assertTrue(mps.finish_residual(result, y, scale, norm))
            self.assertTrue(torch.equal(result, ref))
            self.assertFalse(mps.finish_residual(result, y, scale, norm[:, 0]))

    @torch.inference_mode()
    def test_swiglu_bytes(self):
        for width in (256, 2048, 8192):
            x = (torch.randn(34, width * 2) * 4).bfloat16().to("mps")[1:]
            ref = grouped.swiglu7(x, fast=False)
            act = grouped.swiglu7(x)
            self.assertTrue(torch.equal(act.cpu(), ref.cpu()))
        self.assertIsNone(mps.swiglu(x[..., ::2]))

    @torch.inference_mode()
    def test_head_planning_exact_with_ties(self):
        import torch.nn.functional as F

        torch.manual_seed(520)
        device = torch.device("mps")
        for n in (1, 23, 2048):
            x = torch.randn(n, 16, 512, device=device, dtype=torch.bfloat16)
            w = torch.randn(16, 256, 512, device=device) / 16
            bias = torch.randn(16, 256, device=device) / 10
            w[2].zero_()
            bias[2].zero_()
            x[0].zero_()
            maps = mps.route_heads(x, w, bias, 5.16)
            self.assertEqual(len(maps), 16)
            for h, (tokens, route_weights, order, counts) in enumerate(maps):
                scores = torch.sigmoid(F.linear(x[:, h].float(), w[h]))
                ids = (scores + bias[h]).topk(8, dim=-1).indices
                expected = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * 5.16
                ref = ids.flatten().argsort(stable=True)
                self.assertEqual(torch.bincount(ids.flatten(), minlength=256).tolist(), counts)
                self.assertTrue(torch.equal(order, ref))
                self.assertTrue(torch.equal(tokens, ref // 8))
                self.assertTrue(torch.equal(route_weights, expected.flatten()[ref]))

    @torch.inference_mode()
    def test_expert_reduction_is_repeatable(self):
        x = torch.randn(123 * 8, 512, dtype=torch.bfloat16)
        p = torch.randperm(len(x))
        w = torch.rand(len(x), dtype=torch.float32)
        ref = torch.zeros(123, 512)
        ref.index_add_(0, p // 8, x.float() * w[:, None])
        args = tuple(v.to("mps") for v in (x, w, p))
        out = mps.reduce_experts(*args).cpu()
        for i in range(3):
            self.assertTrue(torch.equal(mps.reduce_experts(*args).cpu(), out))
        self.assertLess((out.float() - ref).norm() / ref.norm(), 0.003)

    @torch.inference_mode()
    def test_repeated_streaming_and_partial_cache(self):
        if not hasattr(torch.mps, "_host_alias_storage"):
            self.skipTest("requires host aliases")
        # A tiny multi-shard stream checks nonzero offsets and mixed-width slot reuse.
        with tempfile.TemporaryDirectory() as temp:
            files, groups, refs = [], [], {}
            for i in range(7):
                path = Path(temp) / f"layer-{i}"
                files.append(path)
                payload = bytearray(200003)
                pair = []
                for j, (off, n) in enumerate(((119, 8192), (31011, 65536))):
                    key = f"{i}/{j}"
                    refs[key] = torch.randint(-128, 128, (n,), dtype=torch.int8)
                    payload[off : off + n] = refs[key].numpy().tobytes()
                    pair.append(metal_stream.Bank(key, off, n, (n,)))
                groups.append(pair)
                path.write_bytes(payload)
            keep = {f"{i}/{i % 2}" for i in range(len(groups))}
            plan = metal_stream.MetalStream(files, groups, keep)
            cache = weights.HostCache(0, 1, "mps")
            for short in (False, True, True, False):
                seen = set()
                for i, path, layer in plan.layers(cache, lambda: None, short_clip=short):
                    for b in groups[i]:
                        seen.add(b.key)
                        self.assertTrue(torch.equal(refs[b.key], layer.get(None, b.key).cpu()))
                self.assertEqual(seen, set(refs))
                self.assertEqual(set(cache.tensors), keep)
            self.assertEqual(cache.vram_used, sum(refs[k].nbytes for k in keep))
            # Closing the iterator simulates a cancelled ComfyUI job while
            # another layer is already in flight.
            stream = plan.layers(cache, lambda: None, short_clip=True)
            next(stream)
            stream.close()
            self.assertEqual(cache.tensors, {})
            self.assertEqual(cache.vram_used, 0)
            self.assertTrue(cache.frozen)
            self.assertFalse(any(t.name.startswith("magi-metal") for t in threading.enumerate()))

    @torch.inference_mode()
    def test_file_cache_reduction_preserves_shared_buffers(self):
        if not hasattr(torch.mps, "_host_alias_storage"):
            self.skipTest("requires host aliases")
        # Scale GiB to 64 KiB for the I/O plan. Only the pressure and
        # process counters are simulated. All files and MPS reads are real.
        unit = 65536
        size = unit * 2
        io = metal_stream
        with tempfile.TemporaryDirectory() as temp:
            files, banks, expected = [], [], []
            for i in range(11):
                path = Path(temp) / f"part-{i}"
                data = bytes([i + 1]) * size
                path.write_bytes(data)
                files.append(path)
                expected.append(data)
                banks.append((io.Bank(f"bank-{i}", 0, size, (size,)),))
            plan = io.MetalStream(files, banks, set())
            plan.paged = {layer[0].key for layer in banks}
            cache = weights.HostCache(0, 1, "mps")
            cache.frozen = True
            with (
                patch.object(io, "_GIB", unit),
                patch.object(io, "vm_stats", return_value=(40 * unit, 0, 0)),
                patch.object(io, "disk_read_bytes", side_effect=[0, 20 * unit] * 3) as reads,
                patch.object(io, "_read", wraps=io._read) as jobs,
            ):
                guard = io.PressureMonitor()
                guard.auto_cache = True
                for count in (11, 11, 11, 8, 8):
                    jobs.reset_mock()
                    for i, _, layer in plan.layers(cache, lambda: None, pressure=guard, short_clip=True):
                        actual = layer.get(None, banks[i][0].key).cpu().numpy().tobytes()
                        self.assertEqual(actual, expected[i])
                    self.assertEqual(jobs.call_count, 22)
                    self.assertEqual(sum(call.args[-1] for call in jobs.call_args_list), count * 2)
                    self.assertFalse(cache.tensors)
                self.assertEqual(reads.call_count, 6)
                self.assertEqual(len(plan.paged), 11)

    @torch.inference_mode()
    def test_tail_only_pass_has_no_expert_reads(self):
        banks = (
            [(), ()] + [(metal_stream.Bank(f"bank{i}", 0, 2048, (2048,)),) for i in range(36)] + [(), ()]
        )
        plan = metal_stream.MetalStream(list(range(40)), banks, set())
        cache = weights.HostCache(0, 1, "mps")
        cache.frozen = True
        with patch.object(metal_stream, "_submit", side_effect=AssertionError("unexpected bank read")):
            results = list(plan.layers(cache, lambda: None, start_layer=38))
        self.assertEqual([x[0] for x in results], [38, 39])
        self.assertFalse(any(t.name.startswith("magi-metal") for t in threading.enumerate()))

    @torch.inference_mode()
    def test_direct_reader_and_synchronization(self):
        if not hasattr(torch.mps, "_host_alias_storage"):
            self.skipTest("requires host aliases")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights"
            raw = bytes(range(256)) * 8192
            path.write_bytes(raw)
            for i in range(5):
                x = metal_stream.read_gguf(path, i * 41, len(raw) - 256, torch.device("mps"))
                y = x.bitwise_xor(37).cpu().bitwise_xor(37)
                self.assertEqual(y.numpy().tobytes(), raw[i * 41 : i * 41 + y.numel()])
                del x


if __name__ == "__main__":
    unittest.main()
