"""Regression coverage for group-aware Qwen dispatch."""

import csv
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtk.qwen_dispatch import QwenDispatcher
from mtk.dispatch import AttentionConfig


def write_table(path, baseline, cooperative, speedup):

    fields = [
        "bits", "ratio", "context",
        "baseline_config", "cooperative_config",
        "speedup"
    ]

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()

        writer.writerow({
            "bits": 4,
            "ratio": 6,
            "context": 4096,
            "baseline_config": baseline,
            "cooperative_config": cooperative,
            "speedup": speedup
        })


@pytest.fixture
def dispatcher(tmp_path):

    g32 = tmp_path / "g32.csv"
    g16 = tmp_path / "g16.csv"

    write_table(g32, "0:8:2", "1:16:2", 1.14)
    write_table(g16, "0:16:4", "1:8:4", 0.98)

    return QwenDispatcher(
        tuning_path=g32,
        group16_path=g16
    )


@pytest.mark.parametrize(
    "group,expected",
    [
        (32, AttentionConfig(True, 16, 2)),
        (16, AttentionConfig(False, 16, 4)),
        (64, AttentionConfig(False, 16, 1))
    ]
)
def test_group_dispatch(dispatcher, group, expected):

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    cache = SimpleNamespace(
        bits=4,
        group_size=group,
        longest=4096,
        keys=SimpleNamespace(
            shape=(64, 64, 2, 64)
        )
    )

    assert dispatcher.select(q, cache) == expected


def test_context_fallback(dispatcher):

    q = mx.zeros(
        (1, 12, 1, 128),
        dtype=mx.float16
    )

    cache = SimpleNamespace(
        bits=4,
        group_size=16,
        longest=8192,
        keys=SimpleNamespace(
            shape=(128, 64, 2, 64)
        )
    )

    assert dispatcher.select(q, cache) == (
        AttentionConfig(False, 16, 1)
    )


def test_default_paths_outside_repository(
    tmp_path, monkeypatch
):
    from mtk.qwen_dispatch import QwenDispatcher

    monkeypatch.chdir(tmp_path)

    dispatcher = QwenDispatcher()

    assert len(dispatcher.configs) == 25

    assert (16, 32, 4096) in dispatcher.configs
    assert (8, 16, 4096) in dispatcher.configs
    assert (4, 16, 8192) in dispatcher.configs
