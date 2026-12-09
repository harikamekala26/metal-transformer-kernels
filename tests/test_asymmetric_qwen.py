from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtk.qwen_adapter import (
    MetalQwenCache,
    AsymmetricMetalQwenCache,
    make_asymmetric_cache
)


def test_adapter_compatibility():

    cache = AsymmetricMetalQwenCache(512)

    assert isinstance(cache, MetalQwenCache)
    assert cache.offset == 0
    assert cache.empty()

    k = mx.ones((127, 2, 128), dtype=mx.float16)
    v = mx.ones((127, 2, 128), dtype=mx.float16)

    cache.resident.append(0, k, v)

    assert cache.offset == 127
    assert cache.size() == 127
    assert not cache.empty()

    assert cache.resident.keys.dtype == mx.int8
    assert cache.resident.values.dtype == mx.uint8

    assert cache.nbytes == cache.resident.nbytes

    cache.enable_fast_decode()

    assert not cache.resident.validate_values
    assert not cache.resident.eager_updates

    cache.resident.append(0, k[:1], v[:1])

    assert cache.offset == 128


@pytest.mark.parametrize("enabled", [False, True])
def test_factory(enabled):

    model = SimpleNamespace(layers=[None] * 28)

    caches = make_asymmetric_cache(
        model, 512, enabled=enabled
    )

    assert len(caches) == 28

    assert all(
        isinstance(c, AsymmetricMetalQwenCache)
        for c in caches
    )

    assert all(
        c.dispatcher is caches[0].dispatcher
        for c in caches
    )

    assert caches[0].dispatcher.enabled == enabled

    assert len({
        id(c.resident) for c in caches
    }) == 28


def test_invalid_model():

    model = SimpleNamespace(layers=[None] * 4)

    with pytest.raises(ValueError):
        make_asymmetric_cache(model, 512)
