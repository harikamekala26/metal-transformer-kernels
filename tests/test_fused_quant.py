import numpy as np
import pytest
import mlx.core as mx
from mtk.device_cache import ResidentPagedCache
from mtk.fused_quant import encode

@pytest.mark.parametrize('bits',[4,8])
@pytest.mark.parametrize('group',[16,32,64,128])
def test_encoder(bits,group):
    cache=ResidentPagedCache(1,2,128,16,bits=bits,group_size=group)
    x=np.random.default_rng(42).normal(size=(3,2,128)).astype(np.float16)
    x[0]=0; x[1,0,0]=65504; x[1,1,0]=np.float16(2**-24)
    x=mx.array(x)
    a,s=cache._encode(x); b,t=encode(x,bits,group)
    mx.eval(a,s,b,t)
    np.testing.assert_array_equal(np.array(s),np.array(t))
    np.testing.assert_array_equal(np.array(a),np.array(b))
