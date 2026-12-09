"""Autotune paged Metal attention for Qwen2.5-1.5B."""

import csv
import time
from pathlib import Path
from itertools import product

import numpy as np
import mlx.core as mx

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention, unpack_device


def run():
    rng = np.random.default_rng(42)
    mx.random.seed(42)

    results = []
    raw = []

    configs = list(product(
        (False, True),
        (1, 2, 4, 8, 16),
        (1, 2, 4)
    ))

    for bits in (8, 4):
        for context in (512, 2048, 4096, 8192, 16384):

            print(
                f"\nPrecision {bits} | Context {context}",
                flush=True
            )

            cache = ResidentPagedCache(
                batch_size=1,
                kv_heads=2,
                head_dim=128,
                max_length=context,
                page_size=64,
                bits=bits,
                group_size=16
            )

            k = mx.random.normal(
                (context, 2, 128)
            ).astype(mx.float16)

            v = mx.random.normal(
                (context, 2, 128)
            ).astype(mx.float16)

            q = mx.random.normal(
                (1, 12, 1, 128)
            ).astype(mx.float16)

            cache.append(0, k, v)
            snapshot = cache.to_device()

            keys, values = unpack_device(snapshot)

            reference = mx.fast.scaled_dot_product_attention(
                q, keys, values,
                scale=128**-0.5
            )

            mx.eval(reference)
            ref = np.array(reference).astype(np.float32)

            def execute(config):
                coop, splits, width = config

                return paged_attention(
                    q,
                    snapshot,
                    cooperative=coop,
                    splits=splits,
                    vector_width=width
                )

            # Validate and warm up every candidate.
            for config in configs:
                out = execute(config)
                mx.eval(out)

                np.testing.assert_allclose(
                    np.array(out).astype(np.float32),
                    ref,
                    atol=0.003,
                    rtol=0.003
                )

                for _ in range(5):
                    mx.eval(execute(config))

            samples = {c: [] for c in configs}

            # Randomized interleaved candidate measurements.
            for repeat in range(20):
                for index in rng.permutation(len(configs)):
                    config = configs[index]

                    start = time.perf_counter()
                    mx.eval(execute(config))
                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    samples[config].append(elapsed)

            baseline = min(
                (c for c in configs if not c[0]),
                key=lambda c: np.median(samples[c])
            )

            cooperative = min(
                (c for c in configs if c[0]),
                key=lambda c: np.median(samples[c])
            )

            # Independently validate selected configurations.
            final = {
                baseline: [],
                cooperative: []
            }

            candidates = [baseline, cooperative]

            for c in candidates:
                for _ in range(20):
                    mx.eval(execute(c))

            for repeat in range(100):
                for index in rng.permutation(2):
                    c = candidates[index]

                    start = time.perf_counter()
                    mx.eval(execute(c))
                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    final[c].append(elapsed)

                    raw.append({
                        "bits": bits,
                        "context": context,
                        "cooperative": int(c[0]),
                        "splits": c[1],
                        "width": c[2],
                        "repeat": repeat,
                        "latency_ms": elapsed
                    })

            a = float(np.median(final[baseline]))
            b = float(np.median(final[cooperative]))

            def encode(c):
                return f"{int(c[0])}:{c[1]}:{c[2]}"

            row = {
                "bits": bits,
                "ratio": 6,
                "context": context,
                "baseline_config": encode(baseline),
                "cooperative_config": encode(cooperative),
                "baseline_ms": a,
                "cooperative_ms": b,
                "baseline_p95": float(
                    np.percentile(final[baseline], 95)
                ),
                "cooperative_p95": float(
                    np.percentile(final[cooperative], 95)
                ),
                "speedup": a / b
            }

            results.append(row)

            print(
                f"Baseline    {encode(baseline)} | {a:.4f} ms"
            )

            print(
                f"Cooperative {encode(cooperative)} | {b:.4f} ms"
            )

            print(f"Speedup: {a/b:.2f}x", flush=True)

            for filename, rows in (
                ("qwen_tuning_g16.csv", results),
                ("qwen_tuning_g16_raw.csv", raw)
            ):
                path = Path("results") / filename

                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=rows[0].keys()
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            del cache, snapshot, keys, values
            del k, v, q, reference
            mx.clear_cache()


if __name__ == "__main__":
    run()
