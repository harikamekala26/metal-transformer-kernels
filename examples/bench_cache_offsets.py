"""Paired benchmark of shared cache-update offsets."""

import csv
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtk.device_cache import ResidentPagedCache

rng = np.random.default_rng(42)

summary = []
raw = []

Path("results").mkdir(exist_ok=True)

for bits in [4, 8, 16]:

    for context in [512, 4096, 8192, 16384]:

        for lazy in [False, True]:

            caches = {}

            shape = (context, 2, 128)

            k = mx.array(
                rng.normal(size=shape).astype(np.float16)
            )

            v = mx.array(
                rng.normal(size=shape).astype(np.float16)
            )

            mx.eval(k, v)

            for reuse in [False, True]:

                cache = ResidentPagedCache(
                    1, 2, 128, context + 128,
                    page_size=64,
                    bits=bits,
                    group_size=16
                )

                cache.append(0, k, v)

                cache.reuse_update_offset = reuse

                cache.validate_values = not lazy
                cache.eager_updates = not lazy

                caches[reuse] = cache

            samples = {False: [], True: []}

            for step in range(120):

                k1 = mx.array(
                    rng.normal(
                        size=(1, 2, 128)
                    ).astype(np.float16)
                )

                v1 = mx.array(
                    rng.normal(
                        size=(1, 2, 128)
                    ).astype(np.float16)
                )

                mx.eval(k1, v1)

                order = [False, True]
                rng.shuffle(order)

                for reuse in order:

                    cache = caches[reuse]

                    start = time.perf_counter()

                    cache.append(0, k1, v1)

                    mx.eval(
                        cache.keys,
                        cache.values,
                        cache.key_scales,
                        cache.value_scales
                    )

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    if step >= 20:

                        samples[reuse].append(elapsed)

                        raw.append({
                            "bits": bits,
                            "context": context,
                            "lazy": int(lazy),
                            "reuse": int(reuse),
                            "step": step - 20,
                            "latency_ms": elapsed
                        })

            a = caches[False]
            b = caches[True]

            for name in [
                "keys", "values",
                "key_scales", "value_scales"
            ]:

                np.testing.assert_array_equal(
                    np.array(getattr(a, name)),
                    np.array(getattr(b, name))
                )

            np.testing.assert_array_equal(
                a.table, b.table
            )

            np.testing.assert_array_equal(
                a.lengths, b.lengths
            )

            old = float(np.median(samples[False]))
            new = float(np.median(samples[True]))

            old_p95 = float(
                np.percentile(samples[False], 95)
            )

            new_p95 = float(
                np.percentile(samples[True], 95)
            )

            speedup = old / new

            accepted = (
                speedup >= 1.05
                and new_p95 <= old_p95
            )

            summary.append({
                "bits": bits,
                "context": context,
                "lazy": int(lazy),
                "baseline_ms": old,
                "optimized_ms": new,
                "baseline_p95": old_p95,
                "optimized_p95": new_p95,
                "speedup": speedup,
                "exact": 1,
                "accepted": int(accepted)
            })

            print(
                f"bits={bits:2d} "
                f"context={context:5d} "
                f"lazy={lazy} "
                f"baseline={old:.4f} ms "
                f"optimized={new:.4f} ms "
                f"speedup={speedup:.3f}x "
                f"accepted={accepted}",
                flush=True
            )

            del caches, a, b, cache
            mx.clear_cache()

for path, rows in [
    ("results/cache_offsets.csv", summary),
    ("results/cache_offsets_raw.csv", raw)
]:

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            lineterminator="\n"
        )

        writer.writeheader()
        writer.writerows(rows)

print(
    "\nAccepted workloads:",
    sum(r["accepted"] for r in summary),
    "/",
    len(summary)
)
