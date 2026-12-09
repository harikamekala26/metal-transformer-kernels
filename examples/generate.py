"""End-to-end transformer inference benchmark."""

import argparse
import csv
import gc
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

from mtk.model import Decoder, ModelConfig
from mtk.dispatch import AttentionDispatcher


BACKENDS = (
    "mlx",
    "mlx_static",
    "fp16",
    "int8",
    "int4",
)


def cache_bytes(caches, backend):
    total = 0

    for state in caches:
        if backend in ("mlx", "mlx_static"):
            total += sum(
                x.nbytes for x in state
                if x is not None
            )
        else:
            total += sum(
                x.nbytes for x in (
                    state.keys,
                    state.values,
                    state.key_scales,
                    state.value_scales,
                    state.table,
                    state.lengths,
                )
            )

    return total


def run(model, prompt, tokens, backend, dispatcher):
    gc.collect()
    mx.clear_cache()

    context = prompt.shape[1]
    steps = tokens.shape[1]

    start = time.perf_counter()

    caches = model.new_cache(backend)

    if backend == "mlx_static":
        for state in caches:
            mx.eval(*state)

    init_ms = (time.perf_counter() - start) * 1000

    mx.reset_peak_memory()

    start = time.perf_counter()

    logits = model(
        prompt, caches,
        backend=backend,
        dispatcher=dispatcher
    )

    mx.eval(logits)

    prefill_ms = (
        time.perf_counter() - start
    ) * 1000

    if backend in ("fp16", "int8", "int4"):
        for cache in caches:
            cache.validate_values = False
            cache.eager_updates = False

    latencies = []

    for step in range(steps):
        token = tokens[:, step:step+1]

        start = time.perf_counter()

        logits = model(
            token, caches,
            offset=context + step,
            backend=backend,
            dispatcher=dispatcher
        )

        mx.eval(logits)

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

    assert bool(mx.all(mx.isfinite(logits)).item())

    result = {
        "backend": backend,
        "context": context,
        "decode_steps": steps,
        "cache_init_ms": init_ms,
        "prefill_ms": prefill_ms,
        "median_decode_ms": float(
            np.median(latencies)
        ),
        "mean_decode_ms": float(
            np.mean(latencies)
        ),
        "p95_decode_ms": float(
            np.percentile(latencies, 95)
        ),
        "tokens_per_second": (
            1000 * steps / sum(latencies)
        ),
        "kv_storage_mib": (
            cache_bytes(caches, backend) / 2**20
        ),
        "peak_memory_mib": (
            mx.get_peak_memory() / 2**20
        ),
    }

    return result, latencies


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=[512, 2048, 4096, 8192]
    )

    parser.add_argument(
        "--steps", type=int, default=64
    )

    parser.add_argument(
        "--repeats", type=int, default=3
    )

    parser.add_argument(
        "--layers", type=int, default=4
    )

    args = parser.parse_args()

    mx.random.seed(42)
    rng = np.random.default_rng(42)

    dispatcher = AttentionDispatcher(
        "results/cooperative_gqa.csv"
    )

    records = []
    raw = []

    for context in args.contexts:
        cfg = ModelConfig(
            layers=args.layers,
            max_length=context + args.steps
        )

        # Same initialization across context lengths.
        mx.random.seed(42)

        model = Decoder(cfg)
        model.set_dtype(mx.float16)
        mx.eval(model.parameters())

        prompt = mx.random.randint(
            0, cfg.vocab_size, (1, context)
        )

        tokens = mx.random.randint(
            0, cfg.vocab_size, (1, args.steps)
        )

        mx.eval(prompt, tokens)

        print(f"\nContext: {context}", flush=True)

        # Warm up every backend before timing.
        for backend in BACKENDS:
            run(
                model, prompt, tokens[:, :4],
                backend, dispatcher
            )

        for repeat in range(args.repeats):
            for backend in rng.permutation(BACKENDS):
                result, latencies = run(
                    model, prompt, tokens,
                    str(backend), dispatcher
                )

                result["repeat"] = repeat
                records.append(result)

                for step, latency in enumerate(latencies):
                    raw.append({
                        "backend": backend,
                        "context": context,
                        "repeat": repeat,
                        "step": step,
                        "latency_ms": latency,
                    })

                print(
                    f"{backend:10} | "
                    f"Run {repeat+1} | "
                    f"Prefill {result['prefill_ms']:.2f} ms | "
                    f"Decode {result['median_decode_ms']:.3f} ms | "
                    f"{result['tokens_per_second']:.2f} tok/s | "
                    f"KV {result['kv_storage_mib']:.2f} MiB",
                    flush=True
                )

                for filename, rows in (
                    ("decoder_optimized_v3.csv", records),
                    ("decoder_optimized_raw_v3.csv", raw),
                ):
                    path = Path("results") / filename
                    path.parent.mkdir(exist_ok=True)

                    with path.open("w", newline="") as f:
                        writer = csv.DictWriter(
                            f, fieldnames=rows[0].keys()
                        )
                        writer.writeheader()
                        writer.writerows(rows)

        del model
        gc.collect()
        mx.clear_cache()

    print("\nMedian results across repeated runs")

    for context in args.contexts:
        print(f"\nContext {context}")

        for backend in BACKENDS:
            rows = [
                r for r in records
                if r["context"] == context
                and r["backend"] == backend
            ]

            tps = np.median([
                r["tokens_per_second"] for r in rows
            ])

            latency = np.median([
                r["median_decode_ms"] for r in rows
            ])

            memory = np.median([
                r["kv_storage_mib"] for r in rows
            ])

            print(
                f"{backend:10} | "
                f"{tps:.2f} tok/s | "
                f"{latency:.3f} ms | "
                f"KV {memory:.2f} MiB"
            )


if __name__ == "__main__":
    main()
