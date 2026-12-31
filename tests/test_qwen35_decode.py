"""Qwen3.5 gated-delta decode: the live-slot PyTorch path and the fused kernels against Kitchen's stand-in."""
import random
from types import SimpleNamespace

import pytest
import torch

from _patches import qwen35_decode as patch

gd = pytest.importorskip('comfy_kitchen.gated_delta')
SM = gd.SLOT_MAX       # 8 through Kitchen 0.2.42, 16 from 0.2.43
B, HK, HV, DK, DV, HID, WIN, TAPS = 1, 4, 8, 128, 128, 256, 3, 4
KD = HK * DK
C = 2 * KD + HV * DV


def test_control_needs_the_host_copy_and_valid_fields():
    ctl = torch.zeros(2 + 3 * SM, dtype=torch.int32)
    assert patch._control(ctl, SM) is None                                  # no tracker attached
    host = torch.zeros((2, 2 + 3 * SM), dtype=torch.int32)
    ctl._as_tracker = {'host': host, 'parity': 1}
    assert patch._control(ctl, SM) is None                                  # not on MPS: Kitchen's own path


def test_take_uses_a_slice_for_leading_rows():
    buf = torch.arange(24.).view(2, 3, 4)
    assert patch._take(buf, 2, (0, 1)).data_ptr() == buf.data_ptr()         # a view, no copy
    assert torch.equal(patch._take(buf, 2, (2, 0)), buf[:, :, [2, 0]])
    assert torch.equal(patch._take(buf, 1, (1,)), buf[:, 1:2])


def test_disabled_or_unknown_calls_use_the_original(monkeypatch):
    seen = []
    original = lambda *a, **k: seen.append(len(a)) or 'original'
    proj = torch.zeros(1, 1, 8)
    ctl = torch.zeros(2 + 3 * SM, dtype=torch.int32)
    assert patch._conv(original, SM, proj, None, torch.zeros(8, 4), None, None, None, ctl) == 'original'
    monkeypatch.setenv('ASFP8_QWEN35_DECODE', '0')
    guarded = patch._guard(lambda *a: 'fast', original, 'conv')
    assert guarded(1, 2, 3) == 'original'
    monkeypatch.setenv('ASFP8_QWEN35_DECODE', '1')
    assert guarded(1, 2, 3) == 'fast' and guarded(1, x=2) == 'original'     # keyword calls keep the original


def _tree(rnd, seq):
    parent = [-1] + [rnd.randrange(-1, r) if rnd.random() < .3 else r - 1 for r in range(1, seq)]
    if rnd.random() < .5:
        parent = [-1] + list(range(seq - 1))
    children = {r: [c for c in range(seq) if parent[c] == r] for r in range(-1, seq)}
    prog = []

    def walk(r, chain):
        for j, c in enumerate(children[r]):
            on_chain = chain and j == 0
            prog.append(c | (32 if on_chain else 0))
            walk(c, on_chain)
    walk(-1, True)
    return parent, prog


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
@pytest.mark.parametrize('mode,steps', [('single', 12), ('tree', 40)])
def test_live_slot_decode_matches_the_stand_in_byte_for_byte(monkeypatch, mode, steps):
    monkeypatch.setenv('ASFP8_QWEN35_DECODE', '1')
    monkeypatch.setenv('ASFP8_QWEN35_DECODE_CHECK', '1')
    monkeypatch.setattr(patch, '_dead', False)
    conv0 = getattr(gd._conv_deferred_torch, '__wrapped__', gd._conv_deferred_torch)
    dec0 = getattr(gd._decode_deferred_torch, '__wrapped__', gd._decode_deferred_torch)
    dev, dt = torch.device('mps'), torch.bfloat16
    g, rnd = torch.Generator().manual_seed(3), random.Random(3)

    def R(*shape, dtype=dt, s=1.0):
        return (torch.randn(*shape, generator=g) * s).to(dtype).to(dev)
    w_a, w_b = R(HV, HID, s=.05), R(HV, HID, s=.05)
    dt_bias, g_decay = R(HV, dtype=torch.float32), -torch.rand(HV, generator=g).to(dev)
    conv_w, norm_w = R(C, TAPS, s=.5), R(DV)

    def side():
        gg = torch.Generator().manual_seed(1)

        def E(*shape, dtype):       # stands in for torch.empty's leftovers
            return torch.randn(*shape, generator=gg).to(dtype).to(dev)
        state = (torch.randn(B, HV, DK, DV, generator=gg) * .05).to(dev)
        state[0, 0, :4, :4] = -0.0
        state[0, 1, 0, :8] = 1e-42
        state[0, 2, 0, :8] = -1e-44
        ctl = torch.zeros(2 + 3 * SM, dtype=torch.int32, device=dev)
        tracker = {'host': torch.zeros((2, 2 + 3 * SM), dtype=torch.int32), 'parity': 0}
        ctl._as_tracker = tracker
        return SimpleNamespace(state=state, conv_state=E(B, C, WIN, dtype=dt), qkv=E(2, B, C, SM, dtype=dt),
                               proj=E(2, B, SM, C, dtype=dt), gates=E(2, B, SM, HV, 2, dtype=torch.float32).abs(),
                               sumsq=E(2, B, SM, HK, 2, dtype=torch.float32).abs(), ctl=ctl, tracker=tracker)
    a, b = side(), side()
    calls = patch._calls
    parity = prev_seq = 0

    def bits(t):
        return t.float().cpu().reshape(-1).view(torch.int32)
    for step in range(steps):
        seq = 1 if mode == 'single' else rnd.randrange(1, SM + 1)
        pending = min(prev_seq, 1) if mode == 'single' else rnd.randrange(0, prev_seq + 1)
        slots = list(range(SM))
        if mode != 'single' and pending:
            slots[:pending] = rnd.sample(range(prev_seq), pending)
        parent, prog = ([-1] * SM, list(range(SM))) if mode == 'single' else _tree(rnd, seq)
        parent = parent + [-1] * (SM - len(parent))
        prog = prog + list(range(len(prog), SM))
        parity ^= 1
        host = torch.tensor([pending, parity] + slots + parent + prog, dtype=torch.int32)
        proj, x, z = R(B, seq, C), R(B, seq, HID), R(B, seq, HV * DV)
        outs = []
        for s, fast in ((a, False), (b, True)):
            s.tracker['parity'] = parity
            s.tracker['host'][parity] = host
            s.ctl.copy_(host)
            args_c = (proj, s.conv_state, conv_w, None, s.proj, s.qkv, s.ctl)
            args_d = (x, w_a, w_b, dt_bias, g_decay, s.state, KD, HK, DK ** -0.5, z, norm_w, 1e-6, s.qkv, s.gates, s.sumsq, s.ctl)
            if fast:
                patch._conv(conv0, SM, *args_c, kernel=False)
                outs.append(patch._decode(dec0, SM, *args_d, kernel=False))
            else:
                conv0(*args_c)
                outs.append(dec0(*args_d))
        where = f'{mode} step {step} seq {seq} pending {pending}'
        assert torch.equal(bits(outs[0]), bits(outs[1])), where
        assert torch.equal(bits(a.state), bits(b.state)), where
        assert torch.equal(bits(a.conv_state), bits(b.conv_state)), where
        assert torch.equal(bits(a.qkv[parity][:, :, :seq]), bits(b.qkv[parity][:, :, :seq])), where
        assert torch.equal(bits(a.gates[parity][:, :seq]), bits(b.gates[parity][:, :seq])), where
        assert torch.equal(bits(a.sumsq[parity][:, :seq]), bits(b.sumsq[parity][:, :seq])), where
        prev_seq = seq
    assert patch._calls == calls + 2 * steps        # the live-slot path ran every time, no fallback


def _stand_in():
    return (getattr(gd._conv_deferred_torch, '__wrapped__', gd._conv_deferred_torch),
            getattr(gd._decode_deferred_torch, '__wrapped__', gd._decode_deferred_torch))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
@pytest.mark.parametrize('key_heads,heads', [(16, 32), (16, 16), (4, 8)])
def test_fused_kernels_match_the_stand_in_byte_for_byte(monkeypatch, key_heads, heads):
    monkeypatch.setenv('ASFP8_QWEN35_DECODE', '1')
    monkeypatch.setenv('ASFP8_QWEN35_DECODE_CHECK', '1')
    monkeypatch.setattr(patch, '_dead', False)
    steps = (('single', 8), ('tree', 24))
    same, ran = patch.compare_paths(key_heads, heads, torch.device('mps'), steps=steps, seed=5, reference=_stand_in(), slot_max=SM)
    assert same and ran == 2 * 32               # both kernels on every step
    same, ran = patch.compare_paths(key_heads, heads, torch.device('mps'), steps=steps, seed=6, slot_max=SM)
    assert same and ran == 2 * 32               # and against the PyTorch live-slot path


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
def test_lookup_tables_hold_what_the_mps_ops_return():
    dev = torch.device('mps')
    conv, sigmoid, silu = patch._luts(dev)
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(4096, generator=g) * 6).to(torch.bfloat16).to(dev)
    idx = x.cpu().view(torch.int16).to(torch.int32) & 0xffff
    y = x.float()
    def bits(t): return t.cpu().view(torch.int16)
    assert torch.equal(bits(conv.cpu()[idx]), bits((y / (1.0 + torch.exp(-y))).to(torch.bfloat16)))
    assert torch.equal(bits(sigmoid.cpu()[idx]), bits(x.sigmoid()))
    assert torch.equal(bits(silu.cpu()[idx]), bits(torch.nn.functional.silu(x)))


def test_kernels_stay_off_when_the_self_test_disagrees(monkeypatch):
    monkeypatch.setattr(patch, 'compare_paths', lambda *a, **k: (False, 40))
    assert patch._selftest(16, 32, torch.device('cpu')) is False
    monkeypatch.setattr(patch, 'compare_paths', lambda *a, **k: (True, 12))      # a kernel declined some steps
    assert patch._selftest(16, 32, torch.device('cpu')) is False
    monkeypatch.setattr(patch, 'compare_paths', lambda *a, **k: (True, 40))
    assert patch._selftest(16, 32, torch.device('cpu')) is True

    def broken(*a, **k):
        raise RuntimeError('no shader compiler')
    monkeypatch.setattr(patch, 'compare_paths', broken)
    assert patch._selftest(16, 32, torch.device('cpu')) is False


def test_kernel_switch(monkeypatch):
    monkeypatch.setattr(patch, '_kernel_dead', False)
    monkeypatch.delenv('ASFP8_QWEN35_DECODE_KERNEL', raising=False)
    assert patch._kernels_wanted()
    monkeypatch.setenv('ASFP8_QWEN35_DECODE_KERNEL', '0')
    assert not patch._kernels_wanted()
    monkeypatch.setenv('ASFP8_QWEN35_DECODE_KERNEL', '1')
    monkeypatch.setattr(patch, '_kernel_dead', True)
    assert not patch._kernels_wanted()


def test_kernel_declines_what_it_does_not_cover():
    bf = torch.bfloat16
    ctl = torch.zeros(26, dtype=torch.int32)
    ctl._as_tracker = {}
    proj = torch.zeros(1, 1, 8, dtype=bf)
    ok = dict(conv_state=torch.zeros(1, 8, 3, dtype=bf), conv_w=torch.zeros(8, 4, dtype=bf), conv_b=None,
              proj_buf=torch.zeros(2, 1, 8, 8, dtype=bf), qkv_buf=torch.zeros(2, 1, 8, 8, dtype=bf))

    def declined(**change):
        a = dict(ok, **change)
        return patch._conv_kernel(change.get('proj', proj), a['conv_state'], a['conv_w'], a['conv_b'], a['proj_buf'], a['qkv_buf'], ctl, 1, 0) is False
    assert declined(conv_b=torch.zeros(8, dtype=bf))                    # a conv bias
    assert declined(proj=torch.zeros(2, 1, 8, dtype=bf))                # batch of two
    assert declined(conv_state=torch.zeros(1, 8, 2, dtype=bf))          # another kernel size
    assert declined(conv_w=torch.zeros(8, 4))                           # fp32 weights
    assert declined(qkv_buf=torch.zeros(2, 1, 8, 16, dtype=bf)[..., ::2])   # not a plain buffer


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
@pytest.mark.parametrize("key_heads,heads", [(4, 8), (16, 16), (16, 32)])
def test_full_width_verify_followed_by_single_and_random_trees(monkeypatch, key_heads, heads):
    monkeypatch.setenv('ASFP8_QWEN35_DECODE', '1')
    same, ran = patch.compare_paths(key_heads, heads, torch.device('mps'),
                                    steps=(('full', 1), ('single', 1), ('tree', 24)), seed=1, reference=_stand_in(),
                                    slot_max=SM, max_rows=SM)
    assert same and ran == 2 * 26


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_control_vector_upload_survives_host_reuse():
    """ComfyUI overwrites the host row two steps later: the copy already issued must keep the old values."""
    from _patches import qwen35_decode as qd
    ctl = torch.zeros(SM * 3 + 2, dtype=torch.int32, device="mps")
    qd._ordered_upload(ctl)
    host = torch.zeros((2, ctl.numel()), dtype=torch.int32)
    seen = []
    for step in range(64):
        row = host[step % 2]
        row[:] = step
        ctl.copy_(row, non_blocking=True)
        seen.append(ctl * 1)
    assert [int(t[0]) for t in seen] == list(range(64)) and all(t.eq(t[0]).all() for t in seen)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
@pytest.mark.parametrize('slot_max', [8, 16])
def test_decode_supports_both_kitchen_slot_layouts(monkeypatch, slot_max):
    """Use the live-slot baseline for the layout the installed Kitchen does not provide."""
    monkeypatch.setenv('ASFP8_QWEN35_DECODE', '1')
    monkeypatch.setattr(patch, '_dead', False)
    same, ran = patch.compare_paths(4, 8, torch.device('mps'),
                                    steps=(('full', 3), ('single', 1), ('tree', 16)), seed=25,
                                    slot_max=slot_max, max_rows=slot_max)
    assert same and ran == 40
