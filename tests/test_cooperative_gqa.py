import numpy as np
import pytest
import mlx.core as mx

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention


@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize("ratio", [2, 4, 8])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("splits", [1, 8])
def test_cooperative(bits, ratio, dim, splits):
    mx.random.seed(42)

    cache = ResidentPagedCache(
        3, 2, dim, 128,
        page_size=16,
        bits=bits,
        group_size=32
    )

    def append(batch, length):
        k = mx.random.normal(
            (length, 2, dim)
        ).astype(mx.float16)

        v = mx.random.normal(
            (length, 2, dim)
        ).astype(mx.float16)

        cache.append(batch, k, v)

    # Interleave allocations to fragment page ownership.
    append(0, 17)
    append(1, 31)
    append(0, 48)

    # Recycle pages and create an empty sequence.
    cache.release(1)
    append(0, 12)
    append(2, 39)

    device = cache.to_device()

    q = mx.random.normal(
        (3, 2 * ratio, 1, dim)
    ).astype(mx.float16)

    for width in (1, 2, 4):
        if dim % (32 * width):
            continue

        baseline = paged_attention(
            q, device,
            splits=splits,
            vector_width=width
        )

        cooperative = paged_attention(
            q, device,
            splits=splits,
            vector_width=width,
            cooperative=True
        )

        mx.eval(baseline, cooperative)

        a = np.array(baseline).astype(np.float32)
        b = np.array(cooperative).astype(np.float32)

        assert np.isfinite(b).all()

        np.testing.assert_allclose(
            a, b, atol=2e-3, rtol=2e-3
        )

        np.testing.assert_array_equal(
            b[1], np.zeros_like(b[1])
        )


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_cooperative_linear(bits):
    mx.random.seed(42)

    cache = ResidentPagedCache(
        1, 2, 128, 128,
        page_size=16,
        bits=bits,
        group_size=32
    )

    k = mx.random.normal(
        (97, 2, 128)
    ).astype(mx.float16)

    v = mx.random.normal(
        (97, 2, 128)
    ).astype(mx.float16)

    cache.append(0, k, v)
    device = cache.to_device()

    assert device.linear_pages

    q = mx.random.normal(
        (1, 8, 1, 128)
    ).astype(mx.float16)

    baseline = paged_attention(q, device)

    cooperative = paged_attention(
        q, device,
        cooperative=True,
        linear_pages=True
    )

    mx.eval(baseline, cooperative)

    np.testing.assert_allclose(
        np.array(baseline),
        np.array(cooperative),
        atol=2e-3,
        rtol=2e-3
    )
