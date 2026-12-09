"""Shape- and quantization-aware Qwen attention dispatch."""

import csv
from pathlib import Path

import mlx.core as mx

from .dispatch import AttentionConfig
from .paged import paged_attention


class QwenDispatcher:

    def __init__(
        self,
        tuning_path=None,
        min_speedup=1.05,
        group16_path=None
    ):
        results_dir = (
            Path(__file__).resolve().parents[2]
            / "results"
        )

        if tuning_path is None:
            tuning_path = results_dir / "qwen_tuning.csv"

        if group16_path is None:
            group16_path = results_dir / "qwen_tuning_g16.csv"

        self.configs = {}

        self._load(
            tuning_path, 32, min_speedup
        )

        if Path(group16_path).exists():
            self._load(
                group16_path, 16, min_speedup
            )

    def _load(self, path, group, min_speedup):

        with Path(path).open() as f:

            for row in csv.DictReader(f):

                if int(row["ratio"]) != 6:
                    continue

                bits = int(row["bits"])
                context = int(row["context"])

                field = (
                    "cooperative_config"
                    if float(row["speedup"]) >= min_speedup
                    else "baseline_config"
                )

                coop, splits, width = map(
                    int, row[field].split(":")
                )

                key = (bits, group, context)

                self.configs[key] = AttentionConfig(
                    bool(coop), splits, width
                )

    def select(self, q, cache):

        fallback = AttentionConfig(False, 16, 1)

        if (
            q.shape != (1, 12, 1, 128)
            or q.dtype != mx.float16
            or cache.keys.shape[1] != 64
            or cache.keys.shape[2] != 2
        ):
            return fallback

        group = (
            32 if cache.bits == 16
            else cache.group_size
        )

        contexts = [
            c for b, g, c in self.configs
            if b == cache.bits and g == group
        ]

        if not contexts:
            return fallback

        if cache.longest > max(contexts) + 512:
            return fallback

        nearest = min(
            contexts,
            key=lambda c: abs(c-cache.longest)
        )

        return self.configs[
            (cache.bits, group, nearest)
        ]

    def __call__(self, q, cache):

        config = self.select(q, cache)

        return paged_attention(
            q,
            cache,
            splits=config.splits,
            vector_width=config.vector_width,
            cooperative=config.cooperative
        )
