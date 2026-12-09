"""Shape- and quantization-aware Qwen attention dispatch."""

import csv
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from .dispatch import AttentionConfig
from .paged import paged_attention


@dataclass(frozen=True)
class TiledAttentionConfig:
    cooperative: bool
    splits: int
    vector_width: int
    tile: int = 1


class QwenDispatcher:

    def __init__(
        self,
        tuning_path=None,
        min_speedup=1.05,
        group16_path=None,
        tiled_paths=None,
        enable_tiled=True
    ):
        results_dir = (
            Path(__file__).resolve().parents[2]
            / "results"
        )

        default_profiles = (
            tuning_path is None
            and group16_path is None
        )

        if tuning_path is None:
            tuning_path = results_dir / "qwen_tuning.csv"

        if group16_path is None:
            group16_path = results_dir / "qwen_tuning_g16.csv"

        self.configs = {}
        self.tiled_configs = {}
        self.enable_tiled = enable_tiled

        self._load(
            tuning_path, 32, min_speedup
        )

        if Path(group16_path).exists():
            self._load(
                group16_path, 16, min_speedup
            )

        if tiled_paths is None:
            tiled_paths = (
                [
                    results_dir / "tiled_attention_qwen.csv",
                    results_dir / "tiled_attention_qwen_g32.csv"
                ]
                if default_profiles else []
            )

        if enable_tiled:
            for path in tiled_paths:
                if Path(path).exists():
                    self._load_tiled(path, min_speedup)

    def _load_tiled(self, path, min_speedup):

        with Path(path).open() as f:
            for row in csv.DictReader(f):

                if int(row["ratio"]) != 6:
                    continue

                bits = int(row["bits"])
                group = int(row["group_size"])
                context = int(row["context"])

                if bits == 16 and group != 32:
                    continue

                baseline = min(
                    ("independent", "cooperative"),
                    key=lambda name: float(row[name + "_ms"])
                )

                baseline_ms = float(
                    row[baseline + "_ms"]
                )

                tiled_ms = float(row["tiled_ms"])

                if tiled_ms <= 0:
                    continue

                if baseline_ms / tiled_ms < min_speedup:
                    continue

                if float(row["tiled_p95_ms"]) > float(
                    row[baseline + "_p95_ms"]
                ):
                    continue

                coop, tile, splits, width = map(
                    int,
                    row["tiled_config"].split(":")
                )

                if (
                    coop != 1
                    or tile not in (2, 4, 8)
                    or splits not in (1, 2, 4, 8, 16)
                    or width not in (1, 2, 4)
                ):
                    continue

                self.tiled_configs[
                    (bits, group, context)
                ] = TiledAttentionConfig(
                    True, splits, width, tile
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

        available = dict(self.configs)

        if self.enable_tiled:
            available.update(self.tiled_configs)

        contexts = [
            c for b, g, c in available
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

        return available[
            (cache.bits, group, nearest)
        ]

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
