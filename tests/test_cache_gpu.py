import numpy as np
import pytest

from mtk.cache import PagedCache


@pytest.mark.gpu
@pytest.mark.parametrize("d,bits,group,width,splits,hk", [
    (64,16,32,1,1,4), (64,16,32,2,16,1), (64,4,16,1,16,1),
    (128,8,32,4,8,2), (128,4,64,4,4,2), (256,8,64,2,1,4), (256,4,32,2,2,4)])
def test_fused_decode(d,bits,group,width,splits,hk):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    from mtk.paged import paged_attention, unpack_device
    rng = np.random.default_rng(390)
    lengths = [35,17,0]
    q = rng.normal(size=(3,4,1,d)).astype(np.float16)
    cache = PagedCache(3,hk,d,47,page_size=16,bits=bits,group_size=group)
    kv = rng.normal(size=(2,3,35,hk,d)).astype(np.float16)
    for start in range(0,35,11):
        for b, length in enumerate(lengths):
            if start<length:
                slices = kv[:,b,start:min(length,start+11)]
                cache.append(b,*slices)
    device = cache.to_device()
    got = np.asarray(paged_attention(mx.array(q),device,splits,width))
    dense = cache.dense()
    for x,ref in zip(unpack_device(device),dense):
        np.testing.assert_array_equal(np.asarray(x),ref.astype(np.float16))
    k,v = dense
    expected = np.zeros_like(q,dtype=np.float32)
    for b,length in enumerate(lengths):
        for h in range(4):
            if length:
                kh = h//(4//hk)
                scores = k[b,kh,:length] @ q[b,h,0].astype(np.float32) / np.sqrt(d)
                weights = np.exp(scores-scores.max())
                expected[b,h,0] = (weights/weights.sum()) @ v[b,kh,:length]
    np.testing.assert_allclose(got,expected,rtol=.002,atol=.0008)


@pytest.mark.gpu
def test_snapshot_survives_release_and_reuse():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from mtk.paged import paged_attention
    cache = PagedCache(1,1,64,16,bits=4)
    x = np.ones((1,1,64), np.float16)
    cache.append(0,x,x)
    first = cache.to_device()
    cache.release(0)
    cache.append(0,-x,-x)
    q = mx.ones((1,1,1,64),dtype=mx.float16)
    np.testing.assert_allclose(np.asarray(paged_attention(q,first)),1,atol=.001)
    np.testing.assert_allclose(np.asarray(paged_attention(q,cache.to_device())),-1,atol=.001)


@pytest.mark.gpu
def test_linear_page_ablation_rejects_fragmentation():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from mtk.paged import paged_attention
    c = PagedCache(2,1,64,24,page_size=8)
    rng = np.random.default_rng(194)
    k,v = rng.normal(size=(2,24,1,64)).astype(np.float16)
    c.append(0,k,v)
    c.append(1,k[:8],v[:8])
    q = mx.array(rng.normal(size=(2,4,1,64)).astype(np.float16))
    snap = c.to_device()
    assert snap.linear_pages
    np.testing.assert_array_equal(np.asarray(paged_attention(q,snap,linear_pages=True)),
                                  np.asarray(paged_attention(q,snap)))
    c.release(0)
    c.append(1,k[:1],v[:1])
    with pytest.raises(ValueError, match="identity page table"):
        paged_attention(q,c.to_device(),linear_pages=True)


@pytest.mark.gpu
@pytest.mark.parametrize("bits",[4,8])
def test_finite_fp16_extreme_reconstruction(bits):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from mtk.paged import paged_attention, unpack_device
    c = PagedCache(1,1,64,1,bits=bits)
    x = np.full((1,1,64),65504,np.float16)
    x[...,1::2] *= -1
    c.append(0,x,x)
    cache = c.to_device()
    q = mx.ones((1,1,1,64),dtype=mx.float16)
    outputs = [*unpack_device(cache), paged_attention(q,cache)]
    for out in outputs:
        got = np.asarray(out).reshape(-1).astype(np.float32)
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got,x.flatten(),rtol=.002,atol=0)
