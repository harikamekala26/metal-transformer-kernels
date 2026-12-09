import numpy as np
import pytest
from mtk.reference import numpy_attention, mlx_attention, sdpa, errors


@pytest.mark.parametrize("g,d,t,causal", [(4,64,5,True),(2,128,1,False),(1,256,7,True)])
def test_oracle(g,d,t,causal):
    rng = np.random.default_rng(34)
    q,k,v = [rng.normal(size=s).astype('f') for s in
             [(2,4,t,d),(2,g,23,d),(2,g,23,d)]]
    q *= 99
    k *= 99
    lens = [23,13]
    out = numpy_attention(q,k,v,lens,causal)
    for b in range(2):
        for h in range(4):
            for i in range(t):
                n = lens[b]-t+i+1 if causal else lens[b]
                kh = h*g//4
                s = k[b,kh,:n].astype('d') @ q[b,h,i] / np.sqrt(d)
                p = np.exp(s-s.max())
                np.testing.assert_allclose(out[b,h,i], p @ v[b,kh,:n]/p.sum(), atol=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("g,d,t,causal", [(4,64,5,True),(2,128,1,False),(1,256,7,True)])
def test_mlx(g,d,t,causal):
    mx = pytest.importorskip("mlx.core",exc_type=ImportError)
    rng = np.random.default_rng(66)
    arrays = [rng.normal(size=s).astype('e') for s in
              [(2,4,t,d),(2,g,23,d),(2,g,23,d)]]
    expected = numpy_attention(*arrays,[23,13],causal)
    for fn in (mlx_attention,sdpa):
        actual = fn(*map(mx.array,arrays),[23,13],causal)
        assert errors(actual,expected)["relative_l2"] < 0.002
