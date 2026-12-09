"""Autotune tiled attention under numerical equivalence constraints."""

import argparse
import csv
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention
from mtk.qwen_dispatch import QwenDispatcher


parser = argparse.ArgumentParser()

parser.add_argument(
    "--contexts",
    nargs="+",
    type=int,
    default=[512, 2048, 4096, 8192, 16384]
)

parser.add_argument(
    "--repeats",
    type=int,
    default=100
)

parser.add_argument(
    "--seeds",
    type=int,
    default=3
)

parser.add_argument(
    "--tag",
    default="full"
)

args = parser.parse_args()

rng = np.random.default_rng(42)

dispatcher = QwenDispatcher(
    enable_tiled=False
)

summary = []
raw = []

Path("results").mkdir(exist_ok=True)


def save(path, rows):

    if not rows:
        return

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            lineterminator="\n"
        )

        writer.writeheader()
        writer.writerows(rows)


def execute(q, cache, config):

    coop, splits, width, tile = config

    out = paged_attention(
        q,
        cache,
        cooperative=coop,
        splits=splits,
        vector_width=width,
        tile=tile
    )

    mx.eval(out)

    return out


for bits, group in [
    (16, 32),
    (8, 16),
    (8, 32),
    (4, 16),
    (4, 32)
]:

    for context in args.contexts:

        print(
            f"\nBits={bits} "
            f"group={group} "
            f"context={context}",
            flush=True
        )

        workloads = []

        for seed in range(args.seeds):

            local = np.random.default_rng(
                42 + seed
            )

            scale = [1.0, 2.0, 4.0][seed % 3]

            cache = ResidentPagedCache(
                batch_size=1,
                kv_heads=2,
                head_dim=128,
                max_length=context + 64,
                page_size=64,
                bits=bits,
                group_size=group
            )

            k = mx.array(
                (
                    local.standard_normal(
                        (context, 2, 128)
                    ) * scale
                ).astype(np.float16)
            )

            v = mx.array(
                local.standard_normal(
                    (context, 2, 128)
                ).astype(np.float16)
            )

            cache.append(0, k, v)

            device = cache.to_device()

            q = mx.array(
                (
                    local.standard_normal(
                        (1, 12, 1, 128)
                    ) * scale
                ).astype(np.float16)
            )

            mx.eval(q)

            workloads.append(
                (q, device)
            )

        q, device = workloads[0]

        old = dispatcher.select(q, device)

        baseline = (
            old.cooperative,
            old.splits,
            old.vector_width,
            1
        )

        candidates = [baseline] + [
            (
                True,
                old.splits,
                old.vector_width,
                tile
            )
            for tile in (2, 4, 8)
        ]

        valid = [baseline]

        for config in candidates[1:]:

            exact = True
            worst_l2 = 0.0

            for q, device in workloads:

                a = np.array(
                    execute(
                        q, device, baseline
                    )
                ).astype(np.float32)

                b = np.array(
                    execute(
                        q, device, config
                    )
                ).astype(np.float32)

                assert np.isfinite(a).all()
                assert np.isfinite(b).all()

                relative_l2 = (
                    np.linalg.norm(a - b)
                    / max(
                        np.linalg.norm(a),
                        1e-12
                    )
                )

                worst_l2 = max(
                    worst_l2,
                    float(relative_l2)
                )

                if not np.array_equal(a, b):
                    exact = False

            print(
                f"  config={config} "
                f"exact={exact} "
                f"max_l2={worst_l2:.9f}",
                flush=True
            )

            if exact:
                valid.append(config)

        q, device = workloads[0]

        samples = {
            c: [] for c in valid
        }

        for config in valid:

            for _ in range(20):
                execute(q, device, config)

        for repeat in range(args.repeats):

            order = list(valid)
            rng.shuffle(order)

            for config in order:

                start = time.perf_counter()

                execute(q, device, config)

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                samples[config].append(elapsed)

                raw.append({
                    "bits": bits,
                    "group_size": group,
                    "context": context,
                    "cooperative": int(config[0]),
                    "splits": config[1],
                    "width": config[2],
                    "tile": config[3],
                    "repeat": repeat,
                    "latency_ms": elapsed
                })

        base_ms = float(
            np.median(samples[baseline])
        )

        base_p95 = float(
            np.percentile(samples[baseline], 95)
        )

        accepted = [baseline]

        for config in valid[1:]:

            median = float(
                np.median(samples[config])
            )

            p95 = float(
                np.percentile(samples[config], 95)
            )

            if (
                base_ms / median >= 1.05
                and p95 <= base_p95
            ):
                accepted.append(config)

        winner = min(
            accepted,
            key=lambda c: np.median(samples[c])
        )

        winner_ms = float(
            np.median(samples[winner])
        )

        winner_p95 = float(
            np.percentile(samples[winner], 95)
        )

        summary.append({
            "bits": bits,
            "group_size": group,
            "context": context,
            "baseline_cooperative": int(baseline[0]),
            "baseline_splits": baseline[1],
            "baseline_width": baseline[2],
            "baseline_ms": base_ms,
            "baseline_p95": base_p95,
            "selected_cooperative": int(winner[0]),
            "selected_splits": winner[1],
            "selected_width": winner[2],
            "selected_tile": winner[3],
            "selected_ms": winner_ms,
            "selected_p95": winner_p95,
            "speedup": base_ms / winner_ms,
            "exact_candidates": len(valid),
            "validation_seeds": args.seeds
        })

        print(
            f"  Selected={winner} "
            f"baseline={base_ms:.4f} ms "
            f"optimized={winner_ms:.4f} ms "
            f"speedup={base_ms/winner_ms:.3f}x",
            flush=True
        )

        prefix = (
            f"results/stable_tiles_{args.tag}"
        )

        save(prefix + ".csv", summary)
        save(prefix + "_raw.csv", raw)

        workloads.clear()

        mx.clear_cache()

print("\nConstrained autotuning completed")
