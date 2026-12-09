"""Validate Qwen-shaped grouped-query attention."""

import numpy as np
import pytest
import mlx.core as mx

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention, unpack_device


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize("context", [127, 512, 4096])
@pytest.mark.parametrize("splits", [1, 4, 8, 16])
@pytest.mark.parametrize("width", [1, 2, 4])
def test_qwen_attention(bits, context, splits, width):
    mx.random.seed(42)

    cache = ResidentPagedCache(
        batch_size=1,
        kv_heads=2,
        head_dim=128,
        max_length=context,
        page_size=64,
        bits=bits,
        group_size=32
    )

    k = mx.random.normal(
        (context, 2, 128)
    ).astype(mx.float16)

    v = mx.random.normal(
        (context, 2, 128)
    ).astype(mx.float16)

    q = mx.random.normal(
        (1, 12, 1, 128)
    ).astype(mx.float16)

    cache.append(0, k, v)
    snapshot = cache.to_device()

    keys, values = unpack_device(snapshot)

    reference = mx.fast.scaled_dot_product_attention(
        q, keys, values,
        scale=128**-0.5
    )

    baseline = paged_attention(
        q, snapshot,
        splits=splits,
        vector_width=width,
        cooperative=False
    )

    candidate = paged_attention(
        q, snapshot,
        splits=splits,
        vector_width=width,
        cooperative=True
    )

    mx.eval(reference, baseline, candidate)

    ref = np.array(reference).astype(np.float32)
    base = np.array(baseline).astype(np.float32)
    out = np.array(candidate).astype(np.float32)

    assert np.isfinite(out).all()

    np.testing.assert_allclose(
        out, base,
        atol=0.002, rtol=0.002
    )

    np.testing.assert_allclose(
        out, ref,
        atol=0.003, rtol=0.003
    )
