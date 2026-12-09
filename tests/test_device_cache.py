import numpy as np
import pytest
import mlx.core as mx
from mtk.cache import PagedCache
from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention, unpack_device

@pytest.mark.parametrize('bits',[4,8,16])
def test_incremental(bits):
    args=(2,2,64,32)
    a=PagedCache(*args,page_size=4,bits=bits)
    b=ResidentPagedCache(*args,page_size=4,bits=bits)
    rng=np.random.default_rng(42)
    for row,n in [(0,3),(1,5),(0,6),(1,1)]:
        k,v=rng.normal(size=(2,n,2,64)).astype(np.float16)
        a.append(row,k,v); b.append(row,mx.array(k),mx.array(v))
        x,y=a.to_device(),b.to_device()
        for u,w in zip(unpack_device(x),unpack_device(y)):
            np.testing.assert_allclose(np.array(u),np.array(w),atol=0.002,rtol=0.002)
        q=mx.array(rng.normal(size=(2,4,1,64)).astype(np.float16))
        np.testing.assert_allclose(np.array(paged_attention(q,x)),np.array(paged_attention(q,y)),atol=0.002,rtol=0.002)
    a.release(0); b.release(0)
    k=rng.normal(size=(7,2,64)).astype(np.float16)
    a.append(0,k,k); b.append(0,mx.array(k),mx.array(k))
    for u,w in zip(unpack_device(a.to_device()),unpack_device(b.to_device())):
        np.testing.assert_allclose(np.array(u),np.array(w),atol=0.002,rtol=0.002)
