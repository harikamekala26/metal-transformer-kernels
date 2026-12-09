"""Measured shape-aware paged attention dispatch."""

import csv
import mlx.core as mx
from pathlib import Path
from dataclasses import dataclass

from .paged import paged_attention


@dataclass(frozen=True)
class AttentionConfig:
    cooperative: bool
    splits: int
    vector_width: int


class AttentionDispatcher:
    def __init__(self, tuning_path, min_speedup=1.05):
        self.configs = {}
        self.min_speedup = min_speedup

        with Path(tuning_path).open() as f:
            for row in csv.DictReader(f):
                bits = int(row["bits"])
                ratio = int(row["ratio"])
                context = int(row["context"])

                use_coop = (
                    float(row["speedup"]) >= min_speedup
                )

                field = (
                    "cooperative_config"
                    if use_coop else "baseline_config"
                )

                coop, splits, width = map(
                    int, row[field].split(":")
                )

                self.configs[
                    (bits, ratio, context)
                ] = AttentionConfig(
                    bool(coop), splits, width
                )

    def select(self, q, cache):
        batch, hq, _, dim = q.shape
        _, page, hk, _ = cache.keys.shape
        ratio = hq // hk

        fallback = AttentionConfig(False, 8, 1)

        # Restrict tuned dispatch to benchmarked shapes.
        if (
            batch != 1 or dim != 128 or hk != 8
            or q.dtype != mx.float16
            or hq % hk != 0
            or page != 64 or cache.group_size != 32
        ):
            return fallback

        contexts = [
            c for bits, r, c in self.configs
            if bits == cache.bits and r == ratio
        ]

        if not contexts:
            return fallback

        if cache.longest < min(contexts):
            return fallback

        # Allow bounded extrapolation for decode tokens
        # following the largest benchmarked prompt.
        if cache.longest > max(contexts) + 512:
            return fallback

        nearest = min(
            contexts,
            key=lambda c: abs(c - cache.longest)
        )

        return self.configs[
            (cache.bits, ratio, nearest)
        ]

    def __call__(self, q, cache):
        config = self.select(q, cache)

        return paged_attention(
            q, cache,
            splits=config.splits,
            vector_width=config.vector_width,
            cooperative=config.cooperative
        )
