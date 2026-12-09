from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtk.stable_dispatch import StableQwenDispatcher


def inputs(bits, group, context):

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    cache = SimpleNamespace(
        bits=bits,
        group_size=group,
        longest=context,
        keys=SimpleNamespace(
            shape=(256, 64, 2, 128)
        )
    )

    return q, cache


@pytest.mark.parametrize(
    "bits,group,tiles",
    [
        (16, 32, [1, 1, 1, 8, 1]),
        (8, 16, [1, 8, 8, 8, 8]),
        (8, 32, [1, 1, 8, 8, 4]),
        (4, 16, [1, 8, 4, 8, 8]),
        (4, 32, [1, 4, 8, 8, 8])
    ]
)
@pytest.mark.parametrize(
    "index,context",
    list(enumerate([
        512, 2048, 4096, 8192, 16384
    ]))
)
def test_stable_selection(
    bits, group, tiles, index, context
):

    dispatcher = StableQwenDispatcher()

    q, cache = inputs(bits, group, context)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == tiles[index]

    dispatcher.enabled = False

    baseline = dispatcher.select(q, cache)

    assert config.splits == baseline.splits

    assert (
        config.vector_width
        == baseline.vector_width
    )


def test_profile_count():

    dispatcher = StableQwenDispatcher()

    assert len(dispatcher.stable_configs) == 16


def test_unsupported_context():

    dispatcher = StableQwenDispatcher()

    q, cache = inputs(4, 16, 32768)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1


def test_unsupported_group():

    dispatcher = StableQwenDispatcher()

    q, cache = inputs(4, 64, 8192)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1


def test_rejected_bucket_retained():

    dispatcher = StableQwenDispatcher()

    q, cache = inputs(16, 32, 4097)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1


def test_stale_profile_rejected():

    dispatcher = StableQwenDispatcher()

    q, cache = inputs(4, 16, 4096)

    key = (4, 16, 4096)

    _, selected = dispatcher.stable_configs[key]

    dispatcher.stable_configs[key] = (
        (True, 16, 128),
        selected
    )

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1


def test_portable_profile_path(
    tmp_path, monkeypatch
):

    monkeypatch.chdir(tmp_path)

    dispatcher = StableQwenDispatcher()

    assert len(dispatcher.stable_configs) == 16
