"""Numerical-equivalence-constrained Qwen attention dispatch."""

import csv
from pathlib import Path

from mtk.qwen_dispatch import (
    QwenDispatcher,
    TiledAttentionConfig
)

from mtk.paged import paged_attention


class StableQwenDispatcher(QwenDispatcher):

    def __init__(
        self,
        profile_path=None,
        enabled=True
    ):

        super().__init__(enable_tiled=False)

        self.enabled = enabled
        self.stable_configs = {}

        if profile_path is None:

            profile_path = (
                Path(__file__).resolve().parents[2]
                / "results"
                / "stable_tiles_full.csv"
            )

        with open(profile_path) as f:

            for row in csv.DictReader(f):

                bits = int(row["bits"])
                group = int(row["group_size"])
                context = int(row["context"])

                tile = int(row["selected_tile"])

                if tile == 1:
                    continue

                if float(row["speedup"]) < 1.05:
                    continue

                if (
                    float(row["selected_p95"])
                    > float(row["baseline_p95"])
                ):
                    continue

                if int(row["validation_seeds"]) < 3:
                    continue

                if int(row["exact_candidates"]) < 2:
                    continue

                baseline = (
                    bool(int(row["baseline_cooperative"])),
                    int(row["baseline_splits"]),
                    int(row["baseline_width"])
                )

                selected = TiledAttentionConfig(
                    bool(int(row["selected_cooperative"])),
                    int(row["selected_splits"]),
                    int(row["selected_width"]),
                    tile
                )

                if (
                    selected.splits != baseline[1]
                    or selected.vector_width != baseline[2]
                ):
                    continue

                self.stable_configs[
                    (bits, group, context)
                ] = (baseline, selected)

    def select(self, q, cache):

        legacy = super().select(q, cache)

        if not self.enabled:
            return legacy

        if tuple(q.shape) != (1, 12, 1, 128):
            return legacy

        import mlx.core as mx

        if q.dtype != mx.float16:
            return legacy

        if cache.keys.shape[1:3] != (64, 2):
            return legacy

        bits = cache.bits

        group = (
            32 if bits == 16
            else cache.group_size
        )

        # Select the nearest original tuning bucket,
        # including buckets where tiling was rejected.
        contexts = [
            c for b, g, c in self.configs
            if b == bits and g == group
        ]

        if not contexts:
            return legacy

        if cache.longest > max(contexts) + 512:
            return legacy

        context = min(
            contexts,
            key=lambda c: abs(c - cache.longest)
        )

        entry = self.stable_configs.get(
            (bits, group, context)
        )

        if entry is None:
            return legacy

        baseline, selected = entry

        actual = (
            legacy.cooperative,
            legacy.splits,
            legacy.vector_width
        )

        # Never apply a profile to a different
        # numerical baseline.
        if actual != baseline:
            return legacy

        return selected

    def __call__(self, q, cache):

        config = self.select(q, cache)

        return paged_attention(
            q,
            cache,
            splits=config.splits,
            vector_width=config.vector_width,
            cooperative=config.cooperative,
            tile=getattr(config, "tile", 1)
        )
