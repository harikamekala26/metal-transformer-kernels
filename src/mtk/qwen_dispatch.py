"""Shape-aware attention dispatch for Qwen2.5."""

import csv
from pathlib import Path

import mlx.core as mx

from .dispatch import AttentionConfig
from .paged import paged_attention


class QwenDispatcher:

    def __init__(
        self,
        tuning_path="results/qwen_tuning.csv",
        min_speedup=1.05
    ):
        self.configs = {}

        with Path(tuning_path).open() as f:
            for row in csv.DictReader(f):

                bits = int(row["bits"])
                context = int(row["context"])

                if int(row["ratio"]) != 6:
                    continue

                field = (
                    "cooperative_config"
                    if float(row["speedup"]) >= min_speedup
                    else "baseline_config"
                )

                coop, splits, width = map(
                    int, row[field].split(":")
                )

                self.configs[(bits, context)] = (
                    AttentionConfig(
                        bool(coop), splits, width
                    )
                )

    def select(self, q, cache):

        fallback = AttentionConfig(False, 16, 1)

        if (
            q.shape != (1, 12, 1, 128)
            or q.dtype != mx.float16
            or cache.keys.shape[1] != 64
            or cache.keys.shape[2] != 2
            or cache.group_size != 32
        ):
            return fallback

        contexts = [
            c for bits, c in self.configs
            if bits == cache.bits
        ]

        if not contexts:
            return fallback

        if cache.longest > max(contexts) + 512:
            return fallback

        nearest = min(
            contexts,
            key=lambda c: abs(c-cache.longest)
        )

        return self.configs[(cache.bits, nearest)]

    def __call__(self, q, cache):

        config = self.select(q, cache)

        return paged_attention(
            q,
            cache,
            splits=config.splits,
            vector_width=config.vector_width,
            cooperative=config.cooperative
        )
