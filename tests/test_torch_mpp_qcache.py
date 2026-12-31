"""Byte-level regression coverage for the guarded MPP query cache."""
import pytest
import torch
import torch.nn.functional as F

from _patches import torch_mpp_qcache as patch


def _available():
    return (torch.backends.mps.is_available()
            and patch._torch_build_supported()
            and patch._hardware())


requires_mpp = pytest.mark.skipif(not _available(), reason='requires a supported MPS device and PyTorch build')


@requires_mpp
@pytest.mark.parametrize('heads,kv,seq', [(30,30,2048),(48,12,2051),(56,56,2111),
                                       (48,12,8306),(56,56,15458)])
@pytest.mark.parametrize('scale', [None, 0., .2])
def test_ragged_strided_gqa_and_scales(monkeypatch, heads, kv, seq, scale):
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setenv('ASFP8_MPP_QCACHE', '1')
    with torch.inference_mode():
        # Interleaved Q/K/V-style storage, nonzero offsets and padded rows.
        torch.manual_seed(seq)
        q = torch.randn(1,seq+2,heads,128,device='mps',dtype=torch.bfloat16)[:,1:-1].transpose(1,2)
        k, v = [torch.randn(1,seq+2,kv,128,device='mps',dtype=torch.bfloat16)[:,1:-1].transpose(1,2)
                for _ in range(2)]
        kw = dict(scale=scale,enable_gqa=heads!=kv)
        expected = F.scaled_dot_product_attention(q,k,v,**kw)
        got = patch.maybe_attention(q,k,v,**kw)
        assert got is not None and not patch._dead
        assert torch.equal(got.cpu().contiguous().view(torch.uint8),expected.cpu().contiguous().view(torch.uint8))
        assert patch._parameters.cache_info().maxsize == 128
        for unsupported in [dict(attn_mask=torch.ones(seq,seq,device='mps',dtype=torch.bool)),
                            dict(is_causal=True), dict(dropout_p=.1)]:
            assert patch.maybe_attention(q,k,v,**dict(kw,**unsupported)) is None
        if heads != kv:
            assert patch.maybe_attention(q,k,v) is None
        monkeypatch.setenv('ASFP8_MPP_QCACHE', '0')
        assert patch.maybe_attention(q,k,v,**kw) is None


def test_cpu_falls_back(monkeypatch):
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    q = torch.zeros(1,30,2048,128,dtype=torch.bfloat16)
    with torch.inference_mode():
        assert patch.maybe_attention(q,q,q) is None


def test_unsupported_build_falls_back(monkeypatch):
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setattr(torch.version,'git_version','unvalidated')
    with torch.inference_mode():
        assert patch.maybe_attention(None,None,None) is None


@pytest.mark.parametrize('version,revision', list(patch._TORCH_BUILDS.items()))
def test_validated_build_requires_matching_revision(monkeypatch, version, revision):
    monkeypatch.setattr(torch, '__version__', version + '+local')
    monkeypatch.setattr(torch.version, 'git_version', revision)
    assert patch._torch_build_supported()
    monkeypatch.setattr(torch.version, 'git_version', 'unvalidated')
    assert not patch._torch_build_supported()


def test_unknown_version_falls_back_even_with_known_revision(monkeypatch):
    monkeypatch.setattr(torch, '__version__', '2.14.2')
    monkeypatch.setattr(torch.version, 'git_version', patch._TORCH_GIT)
    assert not patch._torch_build_supported()


@requires_mpp
@pytest.mark.parametrize('queries,keys', [(8192, 8192), (8200, 8713), (16384, 16896)])
def test_qwen_large_target_queries_use_the_query_cache(monkeypatch, queries, keys):
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setenv('ASFP8_MPP_QCACHE', '1')
    monkeypatch.setenv('ASFP8_QWEN21_FAST', '1')
    monkeypatch.setenv('ASFP8_QWEN21_ATTN', '1')
    with torch.inference_mode():
        torch.manual_seed(keys)
        q = torch.randn(1, queries, 32, 128, device='mps', dtype=torch.bfloat16).transpose(1, 2)
        k, v = [torch.randn(1, keys, 32, 128, device='mps', dtype=torch.bfloat16).transpose(1, 2)
                for _ in range(2)]
        expected = F.scaled_dot_product_attention(q, k, v)
        for layout in (False, True):
            got = patch.maybe_attention(q, k, v, output_bshd=layout)
            assert got is not None and not patch._dead
            assert torch.equal(got.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))
        # 1 MP text-to-image keeps PyTorch's kernel, as do keys shorter than the queries.
        assert patch.maybe_attention(q[:, :, :4096], k[:, :, :4608], v[:, :, :4608]) is None
        assert patch.maybe_attention(q, k[:, :, :8000], v[:, :, :8000]) is None
        if keys != queries:      # equal lengths at 32 heads are also LTX 2.5's scope
            monkeypatch.setenv('ASFP8_QWEN21_ATTN', '0')
            assert patch.maybe_attention(q, k, v) is None


@requires_mpp
@pytest.mark.parametrize('keys', [8192, 8217, 12288])
def test_qwen_edit_layout_and_optouts(monkeypatch, keys):
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setenv('ASFP8_MPP_QCACHE', '1')
    monkeypatch.setenv('ASFP8_QWEN21_FAST', '1')
    monkeypatch.setenv('ASFP8_QWEN21_ATTN', '1')
    with torch.inference_mode():
        torch.manual_seed(keys)
        q = torch.randn(1,4098,32,128,device='mps',dtype=torch.bfloat16)[:,1:-1].transpose(1,2)
        k,v = [torch.randn(1,keys+2,32,128,device='mps',dtype=torch.bfloat16)[:,1:-1].transpose(1,2)
               for _ in range(2)]
        expected = F.scaled_dot_product_attention(q,k,v)
        for layout in (False, True):
            got = patch.maybe_attention(q,k,v,output_bshd=layout)
            assert got is not None and not patch._dead
            assert torch.equal(got.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))
            if layout:
                assert got.transpose(1,2).is_contiguous()
        assert patch.maybe_attention(q,k[:,:,:4104],v[:,:,:4104]) is None
        assert patch.maybe_attention(q,k,v,is_causal=True) is None
        for flag in ('ASFP8_QWEN21_ATTN', 'ASFP8_QWEN21_FAST'):
            monkeypatch.setenv(flag, '0')
            assert patch.maybe_attention(q,k,v,output_bshd=True) is None
            monkeypatch.setenv(flag, '1')


@requires_mpp
@pytest.mark.parametrize('seq', [8192, 16768, 30001, 32769, 44600, 65536, 65537, 131071, 131072])
@pytest.mark.parametrize('enabled', ['0', '1'])
def test_h3_long_interleaved_attention_bytes(monkeypatch, seq, enabled):
    monkeypatch.setenv('ASFP8_H3_LONG_ATTN', enabled)
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setenv('ASFP8_MPP_QCACHE', '1')
    with torch.inference_mode():
        torch.manual_seed(seq)
        # A single random fill at 131,072 tokens would have over 2^31 elements.
        storage = torch.empty(1, seq + 1, 3, 56, 128, device='mps', dtype=torch.bfloat16)
        for chunk in storage.split(8192, dim=1):
            chunk.copy_(torch.randn_like(chunk))
        q, k, v = [storage[:, 1:, i].transpose(1, 2) for i in range(3)]
        expected = F.scaled_dot_product_attention(q, k, v)
        actual = patch.maybe_attention(q, k, v)
        assert actual is not None and not patch._dead
        assert torch.equal(actual.cpu().contiguous().view(torch.uint8),
                           expected.cpu().contiguous().view(torch.uint8))


@requires_mpp
def test_extended_limit_is_h3_only(monkeypatch):
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setenv('ASFP8_MPP_QCACHE', '1')
    with torch.inference_mode():
        small = torch.zeros(1, 1, 1, 128, device='mps', dtype=torch.bfloat16)
        for heads, seq, expected in [(56, 65536, True), (56, 65537, True),
                                     (56, 109484, True), (56, 131072, True), (56, 131073, False),
                                     (30, 32768, True), (30, 32769, False)]:
            q = small.expand(1, heads, seq, 128)
            assert patch._supports(q, q, q, {}) == expected

        monkeypatch.setenv('PYTORCH_MPS_FAST_MATH', '0')
        monkeypatch.setenv('ASFP8_H3_PREFIX_QCACHE', '1')
        q = small.expand(1, 56, 65537, 128)
        k = small.expand(1, 56, 131072, 128)
        over = small.expand(1, 56, 131073, 128)
        assert not patch._supports(q, k, k, {})
        assert patch._supports(q, k, k, {}, h3_protected=True) == patch.current_torch()
        assert not patch._supports(q, over, over, {}, h3_protected=True)
        assert not patch._supports(over, over, over, {})
        assert not patch._supports(k, k, k, {'is_causal': True})
        monkeypatch.setenv('ASFP8_MPP_QCACHE', '0')
        assert not patch._supports(k, k, k, {})


@requires_mpp
def test_direct3d_keeps_separate_limit(monkeypatch):
    from _patches import direct3d_fast
    monkeypatch.setenv('ASFP8_ATTN_BACKEND', 'pytorch')
    monkeypatch.setenv('ASFP8_MPP_QCACHE', '1')
    monkeypatch.setenv('PYTORCH_MPS_FAST_MATH', '0')
    monkeypatch.setenv('ASFP8_DIRECT3D_FAST', '1')
    monkeypatch.setenv('ASFP8_DIRECT3D_ATTN', '1')
    token = direct3d_fast.scope.set(True)
    try:
        with torch.inference_mode():
            small = torch.zeros(1, 1, 1, 96, device='mps', dtype=torch.bfloat16)
            k = small.expand(1, 16, 1024, 96)
            for seq, expected in [(65536, True), (65537, False)]:
                q = small.expand(1, 16, seq, 96)
                assert patch._supports(q, k, k, {}) == expected
    finally:
        direct3d_fast.scope.reset(token)


@pytest.mark.parametrize('heads,seq,expected', [(56,8191,False), (56,8192,True),
                                               (56,65536,True), (56,65537,True),
                                               (56,131071,True), (56,131072,True), (56,131073,False),
                                               (40,44600,False)])
def test_h3_long_schedule_scope_and_optout(monkeypatch, heads, seq, expected):
    from types import SimpleNamespace
    q = SimpleNamespace(shape=(1, heads, seq, 128))
    monkeypatch.setattr(torch, '__version__', '2.14.1')
    monkeypatch.setattr(patch, '_torch_build_supported', lambda: True)
    monkeypatch.delenv('ASFP8_H3_LONG_ATTN', raising=False)
    assert patch._h3_long_schedule(q, q) is expected
    monkeypatch.setattr(torch, '__version__', '2.15.0')
    assert patch._h3_long_schedule(q, q) is expected
    monkeypatch.setenv('ASFP8_H3_LONG_ATTN', '0')
    assert not patch._h3_long_schedule(q, q)
    monkeypatch.setenv('ASFP8_H3_LONG_ATTN', '1')
    monkeypatch.setattr(torch, '__version__', '2.14.0')
    assert not patch._h3_long_schedule(q, q)


@requires_mpp
@pytest.mark.parametrize('rows,keys',[(2051,4159),(12352,24789),(33024,65023),(8193,131072)])
def test_h3_rectangular_protected_rows_require_scope_and_preserve_bytes(monkeypatch,rows,keys):
    if not patch.current_torch():pytest.skip('rectangular validation is 2.14.1/2.15.0 only')
    monkeypatch.setenv('ASFP8_MPP_QCACHE','1')
    monkeypatch.setenv('ASFP8_ATTN_BACKEND','pytorch')
    monkeypatch.setenv('PYTORCH_MPS_FAST_MATH','0')
    monkeypatch.setenv('ASFP8_H3_PREFIX_QCACHE','1')
    with torch.inference_mode():
        torch.manual_seed(rows)
        q=torch.randn(1,keys+2,56,128,device='mps',dtype=torch.bfloat16)[:,1:rows+1].transpose(1,2)
        k,v=[torch.randn(1,keys+2,56,128,device='mps',dtype=torch.bfloat16)[:,1:-1].transpose(1,2) for _ in range(2)]
        assert patch.maybe_attention(q,k,v) is None
        expected=F.scaled_dot_product_attention(q,k,v)
        got=patch.maybe_attention(q,k,v,h3_protected=True)
        assert got is not None and not patch._dead
        assert torch.equal(got.cpu().contiguous().view(torch.uint8),expected.cpu().contiguous().view(torch.uint8))
        monkeypatch.setenv('ASFP8_H3_PREFIX_QCACHE','0')
        assert patch.maybe_attention(q,k,v,h3_protected=True) is None
