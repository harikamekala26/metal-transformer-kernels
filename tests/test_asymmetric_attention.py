import itertools

import mlx.core as mx
import numpy as np
import pytest

from mtk.asymmetric_cache import AsymmetricPagedCache
from mtk.asymmetric_attention import (
    asymmetric_attention,
    unpack_asymmetric
)
from mtk.asymmetric_reference import quantize_dequantize


@pytest.mark.parametrize(
    "kb,vb,kg,vg",
    [
        (8, 4, 16, 16),
        (8, 4, 32, 16),
        (8, 4, 8, 64),
        (4, 8, 16, 32),
        (16, 4, 32, 16),
        (8, 16, 16, 32),
        (16, 16, 32, 32)
    ]
)
@pytest.mark.parametrize("context", [127, 512, 4096])
def test_physical_storage(kb, vb, kg, vg, context):
    mx.random.seed(42)

    k = mx.random.normal(
        (context, 2, 128)
    ).astype(mx.float16)

    v = mx.random.normal(
        (context, 2, 128)
    ).astype(mx.float16)

    cache = AsymmetricPagedCache(
        1, 2, 128, context + 64,
        key_bits=kb,
        value_bits=vb,
        key_group_size=kg,
        value_group_size=vg
    )

    cache.append(0, k[:65], v[:65])
    cache.append(0, k[65:], v[65:])

    actual_k, actual_v = unpack_asymmetric(
        cache.to_device()
    )

    expected_k = quantize_dequantize(
        k, kb, kg
    ).transpose(1, 0, 2)[None]

    expected_v = quantize_dequantize(
        v, vb, vg
    ).transpose(1, 0, 2)[None]

    np.testing.assert_array_equal(
        np.array(actual_k), np.array(expected_k)
    )

    np.testing.assert_array_equal(
        np.array(actual_v), np.array(expected_v)
    )


@pytest.mark.parametrize("context", [127, 512, 4096])
@pytest.mark.parametrize("splits", [1, 4, 16])
@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize(
    "cooperative,tile",
    [(False, 1), (True, 1), (True, 4), (True, 8)]
)
def test_asymmetric_kernel(
    context, splits, width, cooperative, tile
):
    mx.random.seed(42)

    cache = AsymmetricPagedCache(
        1, 2, 128, context,
        key_bits=8,
        value_bits=4
    )

    k = mx.random.normal(
        (context, 2, 128)
    ).astype(mx.float16)

    v = mx.random.normal(
        (context, 2, 128)
    ).astype(mx.float16)

    cache.append(0, k, v)

    q = mx.random.normal(
        (1, 12, 1, 128)
    ).astype(mx.float16)

    device = cache.to_device()

    actual = asymmetric_attention(
        q, device,
        splits=splits,
        vector_width=width,
        cooperative=cooperative,
        tile=tile
    )

    dk, dv = unpack_asymmetric(device)

    expected = mx.fast.scaled_dot_product_attention(
        q, dk, dv,
        scale=128**-0.5
    )

    actual = np.array(actual)
    expected = np.array(expected)

    assert np.isfinite(actual).all()

    np.testing.assert_allclose(
        actual, expected,
        atol=0.003,
        rtol=0.003
    )


def test_actual_compression():
    cache = AsymmetricPagedCache(
        1, 2, 128, 4096
    )

    assert cache.keys.dtype == mx.int8
    assert cache.values.dtype == mx.uint8

    assert cache.keys.shape[-1] == 128
    assert cache.values.shape[-1] == 64

    assert cache.key_scales.shape[-1] == 8
    assert cache.value_scales.shape[-1] == 8

    payload = (
        cache.keys.nbytes
        + cache.values.nbytes
        + cache.key_scales.nbytes
        + cache.value_scales.nbytes
    )

    fp16_bytes = 4096 * 2 * 128 * 4

    assert payload / fp16_bytes == 0.4375


def test_release_and_reuse():
    cache = AsymmetricPagedCache(
        2, 2, 128, 128,
        capacity_pages=2
    )

    x = mx.ones(
        (128, 2, 128),
        dtype=mx.float16
    )

    cache.append(0, x, x)
    cache.release(0)
    cache.append(1, x, x)

    assert cache.lengths.tolist() == [0, 128]
    assert len(cache.free) == 0

    k, v = unpack_asymmetric(cache.to_device())

    assert np.all(np.array(k[0]) == 0)
    assert np.all(np.array(v[0]) == 0)
