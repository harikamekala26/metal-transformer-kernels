from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtk.qwen_dispatch import QwenDispatcher


def make_inputs(bits, group, context):
    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    cache = SimpleNamespace(
        bits=bits,
        group_size=group,
        longest=context,
        keys=SimpleNamespace(
            shape=(
                (context + 63) // 64,
                64,
                2,
                64 if bits == 4 else 128
            )
        )
    )

    return q, cache


@pytest.mark.parametrize(
    "bits,group,context,tile",
    [
        (16, 32, 512, 1),
        (16, 32, 4096, 8),
        (16, 32, 8192, 8),
        (16, 32, 16384, 8),

        (8, 16, 512, 1),
        (8, 16, 4096, 8),
        (8, 16, 8192, 4),
        (8, 16, 16384, 8),

        (4, 16, 512, 1),
        (4, 16, 4096, 4),
        (4, 16, 8192, 8),
        (4, 16, 16384, 8),

        (8, 32, 512, 1),
        (8, 32, 4096, 8),
        (8, 32, 8192, 4),
        (8, 32, 16384, 8),

        (4, 32, 512, 1),
        (4, 32, 4096, 8),
        (4, 32, 8192, 4),
        (4, 32, 16384, 8)
    ]
)
def test_tiled_selection(bits, group, context, tile):
    dispatcher = QwenDispatcher()

    q, cache = make_inputs(bits, group, context)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == tile


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_disable_tiled(bits):
    dispatcher = QwenDispatcher(
        enable_tiled=False
    )

    q, cache = make_inputs(bits, 32, 8192)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1


def test_unsupported_group():
    dispatcher = QwenDispatcher()

    q, cache = make_inputs(4, 64, 8192)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1
    assert not config.cooperative


def test_unsupported_context():
    dispatcher = QwenDispatcher()

    q, cache = make_inputs(4, 16, 32768)

    config = dispatcher.select(q, cache)

    assert getattr(config, "tile", 1) == 1
    assert not config.cooperative


def test_profile_count():
    dispatcher = QwenDispatcher()

    assert len(dispatcher.configs) == 25
    assert len(dispatcher.tiled_configs) == 15


def test_paths_outside_repository(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    dispatcher = QwenDispatcher()

    q, cache = make_inputs(4, 16, 16384)

    config = dispatcher.select(q, cache)

    assert config.tile == 8
