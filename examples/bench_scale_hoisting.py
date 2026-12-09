"""Paired benchmark of explicit quantization-scale reuse."""

import argparse
import csv
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention
from mtk.stable_dispatch import StableQwenDispatcher


parser = argparse.ArgumentParser()

parser.add_argument(
    "--contexts", nargs="+", type=int,
    default=[512, 2048, 4096, 8192, 16384]
)

parser.add_argument(
    "--repeats", type=int, default=100
)

parser.add_argument("--tag", default="full")

args = parser.parse_args()

rng = np.random.default_rng(42)
dispatcher = StableQwenDispatcher()

summary = []
raw = []

Path("results").mkdir(exist_ok=True)


def save(path, rows):

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            lineterminator="\n"
        )

        writer.writeheader()
        writer.writerows(rows)


for bits in [4, 8]:

    for group in [16, 32]:

        for context in args.contexts:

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
                rng.standard_normal(
                    (context, 2, 128)
                ).astype(np.float16)
            )

            v = mx.array(
                rng.standard_normal(
                    (context, 2, 128)
                ).astype(np.float16)
            )

            cache.append(0, k, v)

            device = cache.to_device()

            q = mx.array(
                rng.standard_normal(
                    (1, 12, 1, 128)
                ).astype(np.float16)
            )

            mx.eval(q)

            config = dispatcher.select(q, device)

            kwargs = dict(
                splits=config.splits,
                vector_width=config.vector_width,
                cooperative=config.cooperative,
                tile=getattr(config, "tile", 1)
            )

            def execute(hoist):

                result = paged_attention(
                    q, device,
                    hoist_scales=hoist,
                    **kwargs
                )

                mx.eval(result)

                return result

            baseline = np.array(execute(False))
            optimized = np.array(execute(True))

            assert np.isfinite(baseline).all()
            assert np.isfinite(optimized).all()

            np.testing.assert_array_equal(
                baseline, optimized
            )

            samples = {False: [], True: []}

            for _ in range(20):

                execute(False)
                execute(True)

            for repeat in range(args.repeats):

                order = [False, True]
                rng.shuffle(order)

                for hoist in order:

                    start = time.perf_counter()

                    execute(hoist)

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    samples[hoist].append(elapsed)

                    raw.append({
                        "bits": bits,
                        "group_size": group,
                        "context": context,
                        "hoist_scales": int(hoist),
                        "repeat": repeat,
                        "latency_ms": elapsed
                    })

            base = float(
                np.median(samples[False])
            )

            new = float(
                np.median(samples[True])
            )

            base_p95 = float(
                np.percentile(samples[False], 95)
            )

            new_p95 = float(
                np.percentile(samples[True], 95)
            )

            speedup = base / new

            accepted = (
                speedup >= 1.05
                and new_p95 <= base_p95
            )

            summary.append({
                "bits": bits,
                "group_size": group,
                "context": context,
                "cooperative": int(
                    config.cooperative
                ),
                "splits": config.splits,
                "width": config.vector_width,
                "tile": getattr(config, "tile", 1),
                "baseline_ms": base,
                "optimized_ms": new,
                "baseline_p95": base_p95,
                "optimized_p95": new_p95,
                "speedup": speedup,
                "exact": 1,
                "accepted": int(accepted)
            })

            print(
                f"INT{bits} G{group} "
                f"context={context:5d} "
                f"width={config.vector_width} "
                f"tile={getattr(config, 'tile', 1)} "
                f"baseline={base:.4f} ms "
                f"optimized={new:.4f} ms "
                f"speedup={speedup:.3f}x "
                f"exact=True "
                f"accepted={accepted}",
                flush=True
            )

            prefix = (
                f"results/scale_hoisting_{args.tag}"
            )

            save(prefix + ".csv", summary)
            save(prefix + "_raw.csv", raw)

            mx.clear_cache()

print("\nScale-hoisting benchmark completed")

print(
    "Accepted workloads:",
    sum(r["accepted"] for r in summary),
    "/",
    len(summary)
)
