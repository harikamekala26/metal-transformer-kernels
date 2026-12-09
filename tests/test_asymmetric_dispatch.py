from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtk.asymmetric_dispatch import AsymmetricDispatcher


def make_cache(context):

    return SimpleNamespace(
        keys=SimpleNamespace(
            shape=(256, 64, 2, 128)
        ),
        key_bits=8,
        value_bits=4,
        key_group_size=16,
        value_group_size=16,
        longest=context
    )


@pytest.mark.parametrize(
    "context,expected",
    [
        (512, (True, 16, 4, 1)),
        (2048, (True, 16, 2, 8)),
        (4096, (True, 16, 4, 8)),
        (8192, (True, 16, 4, 8)),
        (16384, (True, 16, 4, 8))
    ]
)
def test_selected_configs(context, expected):

    dispatcher = AsymmetricDispatcher()

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    assert dispatcher.select(
        q, make_cache(context)
    ) == expected


@pytest.mark.parametrize(
    "context", [512, 2048, 4096, 8192, 16384]
)
def test_disabled_tiling(context):

    dispatcher = AsymmetricDispatcher(
        enabled=False
    )

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    assert dispatcher.select(
        q, make_cache(context)
    )[-1] == 1


def test_unsupported_context():

    dispatcher = AsymmetricDispatcher()

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    assert dispatcher.select(
        q, make_cache(32768)
    ) == (False, 16, 1, 1)


def test_unsupported_precision():

    dispatcher = AsymmetricDispatcher()

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    cache = make_cache(8192)
    cache.value_bits = 8

    assert dispatcher.select(
        q, cache
    ) == (False, 16, 1, 1)


def test_independent_working_directory(
    tmp_path, monkeypatch
):

    monkeypatch.chdir(tmp_path)

    dispatcher = AsymmetricDispatcher()

    assert len(dispatcher.configs) == 5
