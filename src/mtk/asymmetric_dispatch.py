"""Profile-guided asymmetric attention dispatch."""

import csv
from pathlib import Path

import mlx.core as mx

from .asymmetric_attention import asymmetric_attention


class AsymmetricDispatcher:

    def __init__(self, tuning_path=None, enabled=True):

        self.enabled = enabled

        if tuning_path is None:
            tuning_path = (
                Path(__file__).resolve().parents[2]
                / "results"
                / "asymmetric_tuning_full.csv"
            )

        self.configs = {}

        with Path(tuning_path).open() as f:

            for row in csv.DictReader(f):

                if tuple(
                    int(row[k]) for k in (
                        "key_bits",
                        "value_bits",
                        "key_group",
                        "value_group"
                    )
                ) != (8, 4, 16, 16):
                    continue

                baseline = (
                    bool(int(row["baseline_cooperative"])),
                    int(row["baseline_splits"]),
                    int(row["baseline_width"]),
                    1
                )

                selected = (
                    bool(int(row["selected_cooperative"])),
                    int(row["selected_splits"]),
                    int(row["selected_width"]),
                    int(row["selected_tile"])
                )

                if (
                    float(row["speedup"]) < 1.05
                    or float(row["selected_p95"])
                    > float(row["baseline_p95"])
                    or int(row["exact_candidates"]) < 3
                    or selected[1:3] != baseline[1:3]
                ):
                    selected = baseline

                self.configs[int(row["context"])] = (
                    baseline, selected
                )

    def select(self, q, cache):

        fallback = (False, 16, 1, 1)

        if (
            q.shape != (1, 12, 1, 128)
            or q.dtype != mx.float16
            or cache.keys.shape[1:3] != (64, 2)
            or (
                cache.key_bits,
                cache.value_bits,
                cache.key_group_size,
                cache.value_group_size
            ) != (8, 4, 16, 16)
            or not self.configs
        ):
            return fallback

        contexts = sorted(self.configs)

        if (
            cache.longest < contexts[0]
            or cache.longest > contexts[-1] + 512
        ):
            return fallback

        nearest = min(
            contexts,
            key=lambda c: abs(c-cache.longest)
        )

        baseline, selected = self.configs[nearest]

        return selected if self.enabled else baseline

    def __call__(self, q, cache):

        cooperative, splits, width, tile = (
            self.select(q, cache)
        )

        return asymmetric_attention(
            q, cache,
            splits=splits,
            vector_width=width,
            cooperative=cooperative,
            tile=tile
        )
