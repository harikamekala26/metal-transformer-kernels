"""Numerically constrained asymmetric attention tuning."""

import argparse
import csv
import itertools
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtk.asymmetric_cache import AsymmetricPagedCache
from mtk.asymmetric_attention import (
    asymmetric_attention,
    unpack_asymmetric
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--contexts", nargs="+", type=int,
        default=[512, 2048, 4096, 8192, 16384]
    )

    parser.add_argument(
        "--repeats", type=int, default=100
    )

    parser.add_argument(
        "--tag", default="full"
    )

    args = parser.parse_args()

    rng = np.random.default_rng(42)
    rows = []
    raw = []

    for context in args.contexts:

        print(f"\nContext {context}", flush=True)

        cache = AsymmetricPagedCache(
            1, 2, 128, context + 64
        )

        mx.random.seed(42)

        k = mx.random.normal(
            (context, 2, 128)
        ).astype(mx.float16)

        v = mx.random.normal(
            (context, 2, 128)
        ).astype(mx.float16)

        cache.append(0, k, v)

        device = cache.to_device()

        q = mx.random.normal(
            (1, 12, 1, 128)
        ).astype(mx.float16)

        dk, dv = unpack_asymmetric(device)

        reference = mx.fast.scaled_dot_product_attention(
            q, dk, dv, scale=128**-0.5
        )

        mx.eval(q, reference)

        reference = np.array(reference)

        def run(config):
            coop, splits, width, tile = config

            out = asymmetric_attention(
                q, device,
                splits=splits,
                vector_width=width,
                cooperative=coop,
                tile=tile
            )

            mx.eval(out)
            return out

        def measure(configs, repeats):

            samples = {c: [] for c in configs}

            for config in configs:
                for _ in range(10):
                    run(config)

            for _ in range(repeats):

                for idx in rng.permutation(len(configs)):

                    config = configs[idx]

                    start = time.perf_counter()
                    run(config)

                    samples[config].append(
                        (time.perf_counter()-start)*1000
                    )

            return samples

        configs = list(itertools.product(
            [False, True],
            [1, 2, 4, 8, 16],
            [1, 2, 4],
            [1]
        ))

        for config in configs:

            np.testing.assert_allclose(
                np.array(run(config)),
                reference,
                atol=0.003,
                rtol=0.003
            )

        initial = measure(configs, 20)

        baseline = min(
            configs,
            key=lambda c: np.median(initial[c])
        )

        baseline_output = np.array(run(baseline))

        candidates = [baseline]

        for tile in (2, 4, 8):

            candidate = (
                True,
                baseline[1],
                baseline[2],
                tile
            )

            if np.array_equal(
                np.array(run(candidate)),
                baseline_output
            ):
                candidates.append(candidate)

        # Check exact equivalence with additional inputs.

        original_q = q

        for seed in (43, 44):

            mx.random.seed(seed)

            q = mx.random.normal(
                (1, 12, 1, 128)
            ).astype(mx.float16)

            mx.eval(q)

            expected = np.array(run(baseline))

            candidates = [
                c for c in candidates
                if np.array_equal(
                    np.array(run(c)),
                    expected
                )
            ]

        q = original_q

        samples = measure(
            candidates, args.repeats
        )

        base_ms = float(np.median(samples[baseline]))
        base_p95 = float(np.percentile(
            samples[baseline], 95
        ))

        selected = baseline

        for candidate in candidates:

            median = float(np.median(samples[candidate]))
            p95 = float(np.percentile(
                samples[candidate], 95
            ))

            if (
                base_ms / median >= 1.05
                and p95 <= base_p95
                and median < np.median(samples[selected])
            ):
                selected = candidate

        selected_ms = float(np.median(samples[selected]))

        selected_p95 = float(np.percentile(
            samples[selected], 95
        ))

        row = {
            "context": context,
            "key_bits": 8,
            "value_bits": 4,
            "key_group": 16,
            "value_group": 16,
            "baseline_cooperative": int(baseline[0]),
            "baseline_splits": baseline[1],
            "baseline_width": baseline[2],
            "baseline_ms": base_ms,
            "baseline_p95": base_p95,
            "selected_cooperative": int(selected[0]),
            "selected_splits": selected[1],
            "selected_width": selected[2],
            "selected_tile": selected[3],
            "selected_ms": selected_ms,
            "selected_p95": selected_p95,
            "speedup": base_ms / selected_ms,
            "exact_candidates": len(candidates)-1
        }

        rows.append(row)

        for config, values in samples.items():

            for repeat, latency in enumerate(values):

                raw.append({
                    "context": context,
                    "cooperative": int(config[0]),
                    "splits": config[1],
                    "width": config[2],
                    "tile": config[3],
                    "repeat": repeat,
                    "latency_ms": latency
                })

        print(
            f"Baseline {baseline}: {base_ms:.4f} ms | "
            f"Selected {selected}: {selected_ms:.4f} ms | "
            f"{base_ms/selected_ms:.3f}x | "
            f"Exact tiled candidates: {len(candidates)-1}",
            flush=True
        )

    Path("results").mkdir(exist_ok=True)

    for name, records in (
        ("asymmetric_tuning", rows),
        ("asymmetric_tuning_raw", raw)
    ):

        path = Path(
            "results", f"{name}_{args.tag}.csv"
        )

        with path.open("w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=records[0].keys(),
                lineterminator="\n"
            )

            writer.writeheader()
            writer.writerows(records)

        print("Saved:", path)


if __name__ == "__main__":
    main()
