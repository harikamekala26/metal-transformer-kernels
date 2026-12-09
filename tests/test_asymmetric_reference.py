import numpy as np
import pytest
import mlx.core as mx

from mtk.asymmetric_reference import (
    quantize_dequantize,
    AsymmetricReferenceCache
)


@pytest.mark.parametrize("bits", [4, 8, 16])
@pytest.mark.parametrize("group", [16, 32, 64, 128])
def test_reconstruction(bits, group):

    rng = np.random.default_rng(42)

    x = mx.array(
        rng.normal(
            size=(1, 2, 127, 128)
        ).astype(np.float16)
    )

    out = quantize_dequantize(x, bits, group)

    mx.eval(out)

    a = np.array(x).astype(np.float32)
    b = np.array(out).astype(np.float32)

    assert a.shape == b.shape
    assert out.dtype == mx.float16
    assert np.isfinite(b).all()

    error = (
        np.linalg.norm(a-b)
        / np.linalg.norm(a)
    )

    if bits == 16:
        np.testing.assert_array_equal(a, b)
    elif bits == 8:
        assert error < 0.02
    else:
        assert error < 0.20


@pytest.mark.parametrize("kb", [4, 8, 16])
@pytest.mark.parametrize("vb", [4, 8, 16])
def test_cache(kb, vb):

    rng = np.random.default_rng(42)

    cache = AsymmetricReferenceCache(
        kb, vb, 16
    )

    k = mx.array(
        rng.normal(
            size=(1, 2, 127, 128)
        ).astype(np.float16)
    )

    v = mx.array(
        rng.normal(
            size=(1, 2, 127, 128)
        ).astype(np.float16)
    )

    pk, pv = cache.update_and_fetch(k, v)

    mx.eval(pk, pv)

    np.testing.assert_array_equal(
        np.array(pk), np.array(k)
    )

    np.testing.assert_array_equal(
        np.array(pv), np.array(v)
    )

    assert cache.offset == 127

    k1 = k[:, :, :1, :]
    v1 = v[:, :, :1, :]

    ak, av = cache.update_and_fetch(k1, v1)

    expected_k = quantize_dequantize(
        mx.concatenate([k, k1], axis=2),
        kb, 16
    )

    expected_v = quantize_dequantize(
        mx.concatenate([v, v1], axis=2),
        vb, 16
    )

    mx.eval(ak, av, expected_k, expected_v)

    np.testing.assert_array_equal(
        np.array(ak), np.array(expected_k)
    )

    np.testing.assert_array_equal(
        np.array(av), np.array(expected_v)
    )

    assert cache.offset == 128

    assert (
        cache.estimated_compressed_nbytes
        <= cache.nbytes
    )


@pytest.mark.parametrize("kg", [8, 16, 32, 64])
@pytest.mark.parametrize("vg", [8, 16, 32, 64, 128])
def test_independent_group_sizes(kg, vg):

    rng = np.random.default_rng(42)

    shape = (1, 2, 127, 128)

    k = mx.array(
        rng.normal(size=shape).astype(np.float16)
    )

    v = mx.array(
        rng.normal(size=shape).astype(np.float16)
    )

    cache = AsymmetricReferenceCache(
        8, 4, kg, value_group_size=vg
    )

    cache.update_and_fetch(k, v)

    k1 = k[:, :, :1, :]
    v1 = v[:, :, :1, :]

    ak, av = cache.update_and_fetch(k1, v1)

    ek = quantize_dequantize(
        mx.concatenate([k, k1], axis=2),
        8, kg
    )

    ev = quantize_dequantize(
        mx.concatenate([v, v1], axis=2),
        4, vg
    )

    mx.eval(ak, av, ek, ev)

    np.testing.assert_array_equal(
        np.array(ak), np.array(ek)
    )

    np.testing.assert_array_equal(
        np.array(av), np.array(ev)
    )

    elements = cache.keys.size

    expected_bytes = (
        elements * 12 // 8
        + elements // kg * 2
        + elements // vg * 2
    )

    assert (
        cache.estimated_compressed_nbytes
        == expected_bytes
    )
