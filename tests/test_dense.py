import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
from mtk.dense import dense

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required")]


def reference(q, k, v, lengths, causal):
    result = np.zeros(q.shape, np.float64)
    for b, length in enumerate(lengths):
        for h in range(q.shape[1]):
            group = h // (q.shape[1] // k.shape[1])
            for i in range(q.shape[2]):
                count = max(0, length - q.shape[2] + i + 1) if causal else length
                if count:
                    scores = k[b, group, :count].astype('d') @ q[b, h, i] / np.sqrt(q.shape[-1])
                    weights = np.exp(scores - scores.max())
                    result[b, h, i] = weights @ v[b, group, :count] / weights.sum()
    return result


@pytest.mark.parametrize("variant,splits,tile,width", [
    ("materialized",1,1,1), ("online",1,1,1), ("tiled",1,1,1),
    ("simd",1,1,1), ("simd",2,2,2), ("simd",4,4,1),
    ("simd",8,8,2), ("simd",16,4,1), ("prefill",1,1,1)])
@pytest.mark.parametrize("heads,dimension,causal,dtype", [
    (4,64,False,np.float32), (2,128,True,np.float16), (1,256,True,np.float32)])
def test_variants(variant, splits, tile, width, heads, dimension, causal, dtype):
    rng = np.random.default_rng(789)
    q,k,v = [rng.normal(size=shape).astype(dtype) for shape in (
        (2,4,5,dimension), (2,heads,19,dimension), (2,heads,19,dimension))]
    lengths = [2,19]
    result = dense(*map(mx.array, (q,k,v)), mx.array(lengths), causal, variant,
                   splits=splits, tile=tile, width=width, simdgroups=4)
    expected = reference(q,k,v,lengths,causal)
    np.testing.assert_allclose(np.array(result), expected,
                               atol=1e-3 if dtype == np.float16 else 4e-6, rtol=2e-4)


def test_extreme_split_and_strides():
    rng = np.random.default_rng(493)
    base = [rng.normal(size=shape).astype('f') for shape in
            ((1,1,4,256), (1,13,2,256), (1,13,2,256))]
    base[0] *= 80
    base[1] *= 80
    q,k,v = [mx.array(x).transpose(0,2,1,3) for x in base]
    out = dense(q,k,v,splits=16,width=4,simdgroups=8)
    expected = reference(*[x.transpose(0,2,1,3) for x in base], [13], True)
    np.testing.assert_allclose(np.array(out), expected, atol=1e-5, rtol=1e-5)


def test_fully_masked_split():
    x = mx.ones((1,1,1,64))
    y = dense(x,x,x,lengths=mx.array([0]),splits=16)
    assert not np.array(y).any()


def test_invalid_indexing_configuration():
    x = mx.ones((1,3,1,64))
    with pytest.raises(ValueError, match="incompatible"):
        dense(x, x[:,:2], x[:,:2])
    with pytest.raises(ValueError, match="width"):
        dense(x,x,x,width=4)
    with pytest.raises(ValueError, match="lengths"):
        dense(x,x,x,mx.ones((3,)))


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_vector_load_from_offset_view(dtype):
    # Row-contiguous slices can still begin one scalar into their backing buffers.
    rng = np.random.default_rng(19)
    host = [rng.normal(size=s+1).astype(dtype) for s in (256, 3*256, 3*256)]
    shapes = [(1,1,1,256), (1,1,3,256), (1,1,3,256)]
    views = [mx.array(a)[1:].reshape(shape) for a, shape in zip(host, shapes)]
    expected = reference(*[a[1:].reshape(shape) for a, shape in zip(host, shapes)],
                         [3], True)
    np.testing.assert_allclose(np.array(dense(*views, width=4)), expected,
                               atol=.001 if dtype == np.float16 else 3e-6, rtol=2e-4)
