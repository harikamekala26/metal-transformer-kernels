import mlx.core as mx
import numpy as np
import pytest

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [16, 32, 64])
@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("context", [127, 1025, 4096])
@pytest.mark.parametrize(
    "cooperative,tile",
    [(False, 1), (True, 1), (True, 4), (True, 8)]
)
def test_exact_scale_hoisting(
    bits, group, width, context, cooperative, tile
):

    rng = np.random.default_rng(42)

    cache = ResidentPagedCache(
        batch_size=1,
        kv_heads=2,
        head_dim=128,
        max_length=context + 64,
        page_size=64,
        bits=bits,
        group_size=group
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

    cache.append(0, k, v)

    device = cache.to_device()

    q = mx.array(
        rng.standard_normal(
            (1, 12, 1, 128)
        ).astype(np.float16)
    )

    kwargs = dict(
        splits=16,
        vector_width=width,
        cooperative=cooperative,
        tile=tile
    )

    baseline = paged_attention(
        q, device,
        hoist_scales=False,
        **kwargs
    )

    optimized = paged_attention(
        q, device,
        hoist_scales=True,
        **kwargs
    )

    mx.eval(baseline, optimized)

    a = np.array(baseline)
    b = np.array(optimized)

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    np.testing.assert_array_equal(a, b)
