"""Benchmark last-token vocabulary projection on Apple Silicon."""

import csv
import gc
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

from mlx_lm import load
from mlx_lm.models.cache import KVCache

from mtk.qwen_forward import last_token_logits


model, tokenizer = load(
    "Qwen/Qwen2.5-1.5B-Instruct",
    trust_remote_code=False
)

model.set_dtype(mx.float16)
mx.eval(model.parameters())

rng = np.random.default_rng(42)

rows = []
summary = []

Path("results").mkdir(exist_ok=True)


def save(filename, records):
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)


for context in (512, 2048, 4096, 8192):

    print(f"\nBenchmarking context {context}", flush=True)

    tokens = mx.array(
        rng.integers(
            100, 10000,
            size=(1, context),
            dtype=np.int32
        )
    )

    mx.eval(tokens)

    def run(optimized):

        caches = [
            KVCache() for _ in model.layers
        ]

        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()

        start = time.perf_counter()

        if optimized:
            out = last_token_logits(
                model, tokens, caches
            )
        else:
            out = model(
                tokens, cache=caches
            )[:, -1, :]

        mx.eval(out)

        latency = (
            time.perf_counter() - start
        ) * 1000

        peak = mx.get_peak_memory() / 2**30

        result = np.array(out).astype(np.float32)

        assert np.isfinite(result).all()

        del caches, out

        return result, latency, peak

    # Warm up both implementations.
    run(False)
    run(True)

    timings = {False: [], True: []}
    peaks = {False: [], True: []}
    errors = []
    agreements = []

    for repeat in range(5):

        outputs = {}

        # Randomized execution order.
        for optimized in rng.permutation([False, True]):

            optimized = bool(optimized)

            out, latency, peak = run(optimized)

            outputs[optimized] = out
            timings[optimized].append(latency)
            peaks[optimized].append(peak)

            rows.append({
                "context": context,
                "repeat": repeat,
                "optimized": optimized,
                "latency_ms": latency,
                "peak_gib": peak
            })

        reference = outputs[False]
        optimized = outputs[True]

        relative_l2 = float(
            np.linalg.norm(reference - optimized)
            / max(np.linalg.norm(reference), 1e-12)
        )

        agreement = bool(
            np.argmax(reference)
            == np.argmax(optimized)
        )

        errors.append(relative_l2)
        agreements.append(agreement)

        np.testing.assert_allclose(
            reference,
            optimized,
            atol=0.01,
            rtol=0.01
        )

        print(
            f"Repeat {repeat + 1}/5 | "
            f"Relative L2 {relative_l2:.8f} | "
            f"Top-1 agreement {agreement}",
            flush=True
        )

    a = float(np.median(timings[False]))
    b = float(np.median(timings[True]))

    mem_a = float(np.median(peaks[False]))
    mem_b = float(np.median(peaks[True]))

    row = {
        "context": context,
        "original_ms": a,
        "optimized_ms": b,
        "speedup": a / b,
        "latency_reduction_pct": 100 * (1 - b / a),
        "original_peak_gib": mem_a,
        "optimized_peak_gib": mem_b,
        "peak_reduction_pct": 100 * (1 - mem_b / mem_a),
        "max_relative_l2": max(errors),
        "top1_agreement": float(np.mean(agreements))
    }

    summary.append(row)

    print(f"\nContext: {context}")
    print(f"Original:  {a:.2f} ms")
    print(f"Optimized: {b:.2f} ms")
    print(f"Speedup:   {a / b:.2f}x")

    print(
        f"Latency reduction: "
        f"{row['latency_reduction_pct']:.2f}%"
    )

    print(
        f"Peak memory: "
        f"{mem_a:.3f} -> {mem_b:.3f} GiB"
    )

    print(
        f"Peak memory reduction: "
        f"{row['peak_reduction_pct']:.2f}%"
    )

    print(f"Max relative L2: {max(errors):.8f}")
    print(f"Top-1 agreement: {np.mean(agreements):.2%}")
    print("Numerical validation passed", flush=True)

    save(
        "results/qwen_projection_bench.csv",
        rows
    )

    save(
        "results/qwen_projection_summary.csv",
        summary
    )

print("\nProjection benchmark completed")
