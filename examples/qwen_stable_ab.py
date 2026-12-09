from mtk.stable_dispatch import StableQwenDispatcher

"""Paired pretrained inference benchmark for tiled attention."""

import argparse
import csv
import gc
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm import load
from mlx_lm.models.cache import KVCache

from mtk.qwen_adapter import (
    make_metal_cache,
    metal_qwen_attention
)

from mtk.qwen_forward import last_token_logits


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

RANKING = [
    10, 26, 14, 9, 27, 2, 24,
    19, 6, 25, 23, 17, 4, 16,
    22, 20, 12, 5, 21, 13, 7,
    3, 11, 18, 1, 8, 15, 0
]


def save(path, rows):
    if not rows:
        return

    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            lineterminator="\n"
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=[512, 4096, 8192]
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=64
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--tag",
        default="full"
    )

    args = parser.parse_args()

    rng = np.random.default_rng(42)

    print("Loading pretrained Qwen model", flush=True)

    model, tokenizer = load(MODEL)

    model.set_dtype(mx.float16)

    mx.eval(model.parameters())

    layers = len(model.layers)

    assert layers == 28

    mixed = [
        4 if i in RANKING[:24] else 8
        for i in range(layers)
    ]

    backends = {
        "native_fp16": (16, 32),
        "metal_fp16": (16, 32),
        "metal_int8": (8, 16),
        "metal_int4": (4, 16),
        "mixed_24": (mixed, 16)
    }

    summary = []
    raw = []
    comparisons = []

    Path("results").mkdir(exist_ok=True)

    def evaluate(
        backend,
        mode,
        prompt,
        targets,
        context,
        repeat
    ):

        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()

        bits, group = backends[backend]

        capacity = (
            context + len(targets)
        )

        if backend == "native_fp16":

            caches = [
                KVCache()
                for _ in model.layers
            ]

        else:

            caches = make_metal_cache(
                model,
                max_length=capacity,
                bits=bits,
                group_size=group
            )

            dispatcher = StableQwenDispatcher(
                enabled=(mode == "tiled")
            )

            for cache in caches:
                cache.dispatcher = dispatcher

        start = time.perf_counter()

        logits = last_token_logits(
            model,
            prompt,
            cache=caches
        )

        mx.eval(logits)

        prefill_ms = (
            time.perf_counter() - start
        ) * 1000

        if backend != "native_fp16":

            for cache in caches:
                cache.enable_fast_decode()

        latencies = []
        outputs = []
        selected_tiles = []

        for step, token in enumerate(targets):

            token_array = mx.array(
                [[int(token)]],
                dtype=mx.int32
            )

            mx.eval(token_array)

            start = time.perf_counter()

            logits = last_token_logits(
                model,
                token_array,
                cache=caches
            )

            mx.eval(logits)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            # Four initial decode steps are warmup.
            if step < 4:
                continue

            values = np.array(
                logits.astype(mx.float32)
            )

            assert np.isfinite(values).all()

            outputs.append(values)

            latencies.append(elapsed)

            tile = 1

            if backend != "native_fp16":

                q = mx.zeros(
                    (1, 12, 1, 128),
                    dtype=mx.float16
                )

                for cache in caches:

                    config = cache.dispatcher.select(
                        q,
                        cache.resident.to_device()
                    )

                    tile = max(
                        tile,
                        getattr(config, "tile", 1)
                    )

            selected_tiles.append(tile)

            raw.append({
                "backend": backend,
                "mode": mode,
                "context": context,
                "repeat": repeat,
                "step": step - 4,
                "latency_ms": elapsed,
                "max_selected_tile": tile
            })

        kv_mib = sum(
            c.nbytes for c in caches
        ) / (1024 ** 2)

        row = {
            "backend": backend,
            "mode": mode,
            "context": context,
            "repeat": repeat,
            "prefill_ms": prefill_ms,
            "mean_decode_ms": float(
                np.mean(latencies)
            ),
            "median_decode_ms": float(
                np.median(latencies)
            ),
            "p95_decode_ms": float(
                np.percentile(latencies, 95)
            ),
            "tokens_per_second": float(
                1000 / np.mean(latencies)
            ),
            "kv_mib": kv_mib,
            "peak_gib": (
                mx.get_peak_memory() / 1024 ** 3
            ),
            "tiled_steps": sum(
                t > 1 for t in selected_tiles
            )
        }

        print(
            f"{backend:14s} "
            f"{mode:8s} "
            f"context={context:5d} "
            f"repeat={repeat} "
            f"tps={row['tokens_per_second']:.3f} "
            f"median={row['median_decode_ms']:.3f} ms "
            f"p95={row['p95_decode_ms']:.3f} ms "
            f"tiled_steps={row['tiled_steps']}",
            flush=True
        )

        return row, np.concatenate(
            outputs,
            axis=0
        )

    with metal_qwen_attention():

        for context in args.contexts:

            prompt = mx.array(
                rng.integers(
                    100, 10000,
                    size=(1, context),
                    dtype=np.int32
                )
            )

            targets = rng.integers(
                100, 10000,
                size=args.steps + 4,
                dtype=np.int32
            )

            mx.eval(prompt)

            for repeat in range(args.repeats):

                jobs = [
                    ("native_fp16", "native")
                ]

                for backend in backends:

                    if backend == "native_fp16":
                        continue

                    jobs.extend([
                        (backend, "legacy"),
                        (backend, "tiled")
                    ])

                rng.shuffle(jobs)

                completed = {}

                for backend, mode in jobs:

                    row, output = evaluate(
                        backend,
                        mode,
                        prompt,
                        targets,
                        context,
                        repeat
                    )

                    summary.append(row)

                    completed[
                        (backend, mode)
                    ] = (row, output)

                for backend in backends:

                    if backend == "native_fp16":
                        continue

                    old, a = completed[
                        (backend, "legacy")
                    ]

                    new, b = completed[
                        (backend, "tiled")
                    ]

                    relative_l2 = (
                        np.linalg.norm(
                            a - b, axis=-1
                        )
                        / np.maximum(
                            np.linalg.norm(
                                a, axis=-1
                            ),
                            1e-12
                        )
                    )

                    agreement = float(
                        np.mean(
                            np.argmax(a, axis=-1)
                            == np.argmax(b, axis=-1)
                        )
                    )

                    # Compare identical precision paths.
                    # Quantization error is not the metric here.
                    assert np.max(relative_l2) <= 0.01, (
                        backend,
                        context,
                        np.max(relative_l2)
                    )

                    assert old["kv_mib"] == new["kv_mib"]

                    speedup = (
                        new["tokens_per_second"]
                        / old["tokens_per_second"]
                    )

                    comparisons.append({
                        "backend": backend,
                        "context": context,
                        "repeat": repeat,
                        "legacy_tps": old[
                            "tokens_per_second"
                        ],
                        "tiled_tps": new[
                            "tokens_per_second"
                        ],
                        "speedup": speedup,
                        "mean_relative_l2": float(
                            np.mean(relative_l2)
                        ),
                        "max_relative_l2": float(
                            np.max(relative_l2)
                        ),
                        "top1_agreement": agreement,
                        "kv_mib": new["kv_mib"],
                        "tiled_steps": new["tiled_steps"]
                    })

                    print(
                        f"PAIR {backend} "
                        f"context={context} "
                        f"speedup={speedup:.3f}x "
                        f"agreement={agreement:.4f}",
                        flush=True
                    )

                prefix = (
                    f"results/qwen_stable_ab_{args.tag}"
                )

                save(prefix + ".csv", summary)

                save(prefix + "_raw.csv", raw)

                save(
                    prefix + "_comparisons.csv",
                    comparisons
                )

    print("\nAll paired comparisons completed")


if __name__ == "__main__":
    main()
