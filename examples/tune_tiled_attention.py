"""Controlled autotuning of multi-token cooperative Metal attention."""

import argparse
import csv
import itertools
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention, unpack_device


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=[512, 4096, 8192, 16384]
    )

    parser.add_argument(
        "--ratios",
        nargs="+",
        type=int,
        default=[6]
    )

    parser.add_argument(
        "--bits",
        nargs="+",
        type=int,
        default=[16, 8, 4]
    )

    parser.add_argument(
        "--groups",
        nargs="+",
        type=int,
        default=[16]
    )

    parser.add_argument(
        "--tune-repeats",
        type=int,
        default=15
    )

    parser.add_argument(
        "--final-repeats",
        type=int,
        default=100
    )

    parser.add_argument(
        "--tag",
        default="qwen"
    )

    args = parser.parse_args()

    rng = np.random.default_rng(42)

    summary = []
    tuning_raw = []
    final_raw = []

    configurations = []

    for splits, width in itertools.product(
        (1, 2, 4, 8, 16),
        (1, 2, 4)
    ):

        configurations.append(
            (False, 1, splits, width)
        )

        for tile in (1, 2, 4, 8):

            configurations.append(
                (True, tile, splits, width)
            )

    def family(config):

        cooperative, tile, _, _ = config

        if not cooperative:
            return "independent"

        if tile == 1:
            return "cooperative"

        return "tiled"

    def config_string(config):

        cooperative, tile, splits, width = config

        return (
            f"{int(cooperative)}:"
            f"{tile}:{splits}:{width}"
        )

    def save(filename, rows):

        if not rows:
            return

        path = Path("results") / filename

        with path.open("w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0]),
                lineterminator="\n"
            )

            writer.writeheader()
            writer.writerows(rows)

    Path("results").mkdir(exist_ok=True)

    workloads = [
        (bits, group, ratio, context)
        for bits, group, ratio, context
        in itertools.product(
            args.bits,
            args.groups,
            args.ratios,
            args.contexts
        )
        if bits != 16 or group == args.groups[0]
    ]

    for bits, group, ratio, context in workloads:

        hk = 2
        d = 128

        cache = ResidentPagedCache(
            batch_size=1,
            kv_heads=hk,
            head_dim=d,
            max_length=context,
            page_size=64,
            bits=bits,
            group_size=group
        )

        k = mx.array(
            rng.standard_normal(
                (context, hk, d)
            ).astype(np.float16)
        )

        v = mx.array(
            rng.standard_normal(
                (context, hk, d)
            ).astype(np.float16)
        )

        q = mx.array(
            rng.standard_normal(
                (1, hk * ratio, 1, d)
            ).astype(np.float16)
        )

        cache.append(0, k, v)

        device = cache.to_device()

        dk, dv = unpack_device(device)

        reference = (
            mx.fast.scaled_dot_product_attention(
                q, dk, dv,
                scale=d ** -0.5
            )
        )

        mx.eval(q, reference)

        reference_np = np.array(reference)

        workload = {
            "bits": bits,
            "group_size": group,
            "ratio": ratio,
            "context": context
        }

        def execute(config):

            cooperative, tile, splits, width = config

            return paged_attention(
                q,
                device,
                splits=splits,
                vector_width=width,
                cooperative=cooperative,
                tile=tile
            )

        def measure(config):

            start = time.perf_counter()

            out = execute(config)

            mx.eval(out)

            return (
                time.perf_counter() - start
            ) * 1000

        print(
            f"\nPrecision={bits} "
            f"Group={group} "
            f"GQA={ratio} "
            f"Context={context}",
            flush=True
        )

        # Compile, validate and warm up every candidate.
        for config in configurations:

            out = execute(config)
            mx.eval(out)

            np.testing.assert_allclose(
                np.array(out),
                reference_np,
                atol=3e-3,
                rtol=3e-3,
                err_msg=str(config)
            )

            for _ in range(5):
                measure(config)

        # Interleave all candidates to reduce ordering bias.
        samples = {
            config: []
            for config in configurations
        }

        for repeat in range(args.tune_repeats):

            order = configurations.copy()
            rng.shuffle(order)

            for config in order:

                latency = measure(config)

                samples[config].append(latency)

                tuning_raw.append({
                    **workload,
                    "family": family(config),
                    "config": config_string(config),
                    "repeat": repeat,
                    "latency_ms": latency
                })

        winners = {}

        for name in (
            "independent",
            "cooperative",
            "tiled"
        ):

            candidates = [
                c for c in configurations
                if family(c) == name
            ]

            winners[name] = min(
                candidates,
                key=lambda c: np.median(samples[c])
            )

        # Retest winners using fresh timing samples.
        final = {
            name: []
            for name in winners
        }

        for _ in range(20):
            for config in winners.values():
                measure(config)

        for repeat in range(args.final_repeats):

            order = list(winners)
            rng.shuffle(order)

            for name in order:

                config = winners[name]

                latency = measure(config)

                final[name].append(latency)

                final_raw.append({
                    **workload,
                    "family": name,
                    "config": config_string(config),
                    "repeat": repeat,
                    "latency_ms": latency
                })

        row = dict(workload)

        for name, values in final.items():

            row[name + "_config"] = config_string(
                winners[name]
            )

            row[name + "_ms"] = float(
                np.median(values)
            )

            row[name + "_p95_ms"] = float(
                np.percentile(values, 95)
            )

        baseline = min(
            row["independent_ms"],
            row["cooperative_ms"]
        )

        row["tiled_vs_independent"] = (
            row["independent_ms"]
            / row["tiled_ms"]
        )

        row["tiled_vs_cooperative"] = (
            row["cooperative_ms"]
            / row["tiled_ms"]
        )

        row["tiled_vs_best_baseline"] = (
            baseline / row["tiled_ms"]
        )

        row["selected_family"] = min(
            final,
            key=lambda name: row[name + "_ms"]
        )

        summary.append(row)

        for name in winners:

            print(
                f"  {name:12s} "
                f"config={row[name+'_config']:10s} "
                f"median={row[name+'_ms']:.4f} ms "
                f"p95={row[name+'_p95_ms']:.4f} ms",
                flush=True
            )

        print(
            f"  Tiled vs cooperative: "
            f"{row['tiled_vs_cooperative']:.3f}x"
        )

        print(
            f"  Tiled vs best baseline: "
            f"{row['tiled_vs_best_baseline']:.3f}x"
        )

        print(
            f"  Winner: {row['selected_family']}",
            flush=True
        )

        save(
            f"tiled_attention_{args.tag}.csv",
            summary
        )

        save(
            f"tiled_attention_{args.tag}_tuning_raw.csv",
            tuning_raw
        )

        save(
            f"tiled_attention_{args.tag}_final_raw.csv",
            final_raw
        )

    print("\nAll workloads completed")


if __name__ == "__main__":
    main()
