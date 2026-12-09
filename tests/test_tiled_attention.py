import itertools

import mlx.core as mx
import numpy as np
import pytest

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention, unpack_device


CASES = list(itertools.product(
    (16, 8, 4),
    (2, 4, 8),
    (127, 512, 1025),
    (1, 4, 16)
))


@pytest.mark.parametrize(
    "bits,tile,context,splits",
    CASES
)
def test_tiled_attention(bits, tile, context, splits):

    rng = np.random.default_rng(42)

    cache = ResidentPagedCache(
        batch_size=1,
        kv_heads=2,
        head_dim=128,
        max_length=context,
        page_size=64,
        bits=bits,
        group_size=16
    )

    k = mx.array(
        rng.standard_normal(
            (context, 2, 128)
        ).astype(np.float16)
    )

    v = mx.array(
        rng.standard_normal(
            (context, 2, 128)
        ).astype(np.float16)
    )

    q = mx.array(
        rng.standard_normal(
            (1, 12, 1, 128)
        ).astype(np.float16)
    )

    cache.append(0, k, v)
    device = cache.to_device()

    baseline = paged_attention(
        q, device,
        splits=splits,
        vector_width=2,
        cooperative=True
    )

    result = paged_attention(
        q, device,
        splits=splits,
        vector_width=2,
        cooperative=True,
        tile=tile
    )

    dk, dv = unpack_device(device)

    reference = mx.fast.scaled_dot_product_attention(
        q, dk, dv,
        scale=128 ** -0.5
    )

    mx.eval(baseline, result, reference)

    np.testing.assert_allclose(
        np.array(result),
        np.array(baseline),
        atol=2e-3,
        rtol=2e-3
    )

    np.testing.assert_allclose(
        np.array(result),
        np.array(reference),
        atol=3e-3,
        rtol=3e-3
    )
