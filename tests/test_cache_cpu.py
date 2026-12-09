import numpy as np
import pytest

from mtk.cache import PagedCache, pack_int4, unpack_int4


def test_signed_nibbles():
    x = np.arange(-8,8,dtype=np.int8)
    np.testing.assert_array_equal(unpack_int4(pack_int4(x)), x)
    assert list(pack_int4(np.array([-1, 1, -8, 7]))) == [0x1F,0x78]


@pytest.mark.parametrize("bits", [4,8,16])
def test_page_ownership_quantization_and_accounting(bits):
    rng = np.random.default_rng(479)
    a,b = rng.uniform(-2,2,(2,11,2,64)).astype(np.float16)
    c = PagedCache(2,2,64,12,page_size=4,bits=bits,group_size=16,capacity_pages=4)
    c.append(0,a[:3],b[:3])
    c.append(1,b[:4],a[:4])
    c.append(0,a[3:],b[3:])
    assert c.table[0].tolist() == [0,2,3]
    before = c.table.copy()
    with pytest.raises(BufferError):
        c.append(1,b[4:5],a[4:5])
    np.testing.assert_array_equal(c.table,before)
    for recovered, original in zip(c.dense(),(a,b)):
        np.testing.assert_allclose(recovered[0,:,:11], original.transpose(1,0,2),
                                   atol={16:0,8:.009,4:.145}[bits], rtol=0)
        assert np.all(recovered[1,:,4:] == 0)
    r = c.memory_report()
    assert r["raw_compression"] == 16/bits
    assert r["actual_compression"] < 16/bits
    assert r["free_capacity_bytes"] == 0 and r["tail_padding_bytes"] > 0
    c.release(0)
    c.append(1,a[4:11],b[4:11])
    assert np.all(c.table[0] == -1)
    assert c.table[1].tolist() == [1,3,2]
    c.release(1)
    c.release(1)
    assert c.memory_report()["free_capacity_bytes"] == r["payload_bytes"] + r["scale_bytes"]


def test_failed_append_is_atomic_and_zero_scale_is_finite():
    c = PagedCache(1,1,64,4,bits=4)
    x = np.zeros((1,1,64),dtype=np.float16)
    with pytest.raises(ValueError):
        c.append(0,x,x+np.nan)
    assert c.lengths.tolist() == [0] and np.all(c.table == -1)
    c.append(0,x,x)
    for y in c.dense():
        np.testing.assert_array_equal(y, 0)


def test_index_capacity_checked_before_allocation():
    with pytest.raises(ValueError,match="indexing limits"):
        PagedCache(1,1,64,1,capacity_pages=2**31)
