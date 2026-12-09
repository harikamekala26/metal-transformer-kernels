"""Benchmark separate versus dual-input KV encoding."""

import argparse
import csv
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtk.fused_quant import encode
from mtk.fused_kv import encode_kv


parser = argparse.ArgumentParser()

parser.add_argument(
    "--tokens",
    nargs="+",
    type=int,
    default=[1, 16, 128, 512, 4096]
)

parser.add_argument(
    "--repeats", type=int, default=100
)

parser.add_argument(
    "--tag", default="full"
)

args = parser.parse_args()

rng = np.random.default_rng(42)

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

    for group in [16, 32, 64]:

        for heads in [2, 8]:

            for tokens in args.tokens:

                shape = (tokens, heads, 128)

                k = mx.array(
                    rng.normal(size=shape)
                    .astype(np.float16)
                )

                v = mx.array(
                    rng.normal(size=shape)
                    .astype(np.float16)
                )

                mx.eval(k, v)

                def separate():

                    out = (
                        *encode(k, bits, group),
                        *encode(v, bits, group)
                    )

                    mx.eval(*out)

                    return out

                def fused():

                    out = encode_kv(
                        k, v, bits, group
                    )

                    mx.eval(*out)

                    return out

                a = separate()
                b = fused()

                for x, y in zip(a, b):

                    np.testing.assert_array_equal(
                        np.array(x), np.array(y)
                    )

                functions = {
                    "separate": separate,
                    "fused": fused
                }

                samples = {
                    name: [] for name in functions
                }

                for fn in functions.values():

                    for _ in range(20):
                        fn()

                for repeat in range(args.repeats):

                    order = list(functions)
                    rng.shuffle(order)

                    for name in order:

                        start = time.perf_counter()

                        functions[name]()

                        elapsed = (
                            time.perf_counter() - start
                        ) * 1000

                        samples[name].append(elapsed)

                        raw.append({
                            "bits": bits,
                            "group_size": group,
                            "heads": heads,
                            "tokens": tokens,
                            "mode": name,
                            "repeat": repeat,
                            "latency_ms": elapsed
                        })

                old = float(
                    np.median(samples["separate"])
                )

                new = float(
                    np.median(samples["fused"])
                )

                old_p95 = float(
                    np.percentile(
                        samples["separate"], 95
                    )
                )

                new_p95 = float(
                    np.percentile(
                        samples["fused"], 95
                    )
                )

                speedup = old / new

                accepted = (
                    speedup >= 1.05
                    and new_p95 <= old_p95
                )

                summary.append({
                    "bits": bits,
                    "group_size": group,
                    "heads": heads,
                    "tokens": tokens,
                    "baseline_ms": old,
                    "fused_ms": new,
                    "baseline_p95": old_p95,
                    "fused_p95": new_p95,
                    "speedup": speedup,
                    "exact": 1,
                    "accepted": int(accepted)
                })

                print(
                    f"INT{bits} G{group} "
                    f"H{heads} T{tokens:4d} "
                    f"separate={old:.4f} ms "
                    f"fused={new:.4f} ms "
                    f"speedup={speedup:.3f}x "
                    f"accepted={accepted}",
                    flush=True
                )

                prefix = (
                    f"results/fused_kv_{args.tag}"
                )

                save(prefix + ".csv", summary)
                save(prefix + "_raw.csv", raw)

                mx.clear_cache()

print("\nDual-input encoder benchmark completed")

print(
    "Accepted workloads:",
    sum(r["accepted"] for r in summary),
    "/",
    len(summary)
)

decode = [
    r for r in summary
    if r["tokens"] == 1
]

if decode:

    print(
        "Median single-token speedup:",
        np.median([
            r["speedup"] for r in decode
        ])
    )
