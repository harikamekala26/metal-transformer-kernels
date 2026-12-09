"""Component-level and end-to-end Qwen decode profiling."""

import argparse
import csv
import gc
import time
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import mlx.core as mx

from mlx_lm import load
from mlx_lm.models.cache import KVCache

from mtk.qwen_adapter import (
    make_metal_cache,
    metal_qwen_attention,
    MetalQwenCache
)

from mtk.qwen_forward import last_token_logits

from mtk.device_cache import ResidentPagedCache
from mtk.qwen_dispatch import QwenDispatcher


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

RANKING = [
    10, 26, 14, 9, 27, 2, 24,
    19, 6, 25, 23, 17, 4, 16,
    22, 20, 12, 5, 21, 13, 7,
    3, 11, 18, 1, 8, 15, 0
]


def precision_map(count):
    bits = [8] * 28

    for layer in RANKING[:count]:
        bits[layer] = 4

    return bits


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


@contextmanager
def component_profiler(records):

    original_append = ResidentPagedCache.append
    original_dispatch = QwenDispatcher.__call__
    original_to_device = ResidentPagedCache.to_device

    def append(self, b, k, v):

        # Materialize upstream QKV computation separately.
        start = time.perf_counter()
        mx.eval(k, v)
        records["upstream_kv_dependencies"].append(
            elapsed_ms(start)
        )

        start = time.perf_counter()

        result = original_append(self, b, k, v)

        mx.eval(
            self.keys,
            self.values,
            self.key_scales,
            self.value_scales
        )

        records["cache_append"].append(
            elapsed_ms(start)
        )

        return result

    def to_device(self):

        start = time.perf_counter()

        result = original_to_device(self)

        mx.eval(result.table, result.lengths)

        records["page_metadata"].append(
            elapsed_ms(start)
        )

        return result

    def dispatch(self, q, cache):

        start = time.perf_counter()
        mx.eval(q)

        records["query_dependencies"].append(
            elapsed_ms(start)
        )

        start = time.perf_counter()

        result = original_dispatch(self, q, cache)

        mx.eval(result)

        records["paged_attention"].append(
            elapsed_ms(start)
        )

        return result

    ResidentPagedCache.append = append
    ResidentPagedCache.to_device = to_device
    QwenDispatcher.__call__ = dispatch

    try:
        yield
    finally:
        ResidentPagedCache.append = original_append
        ResidentPagedCache.to_device = original_to_device
        QwenDispatcher.__call__ = original_dispatch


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
        default=32
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    args = parser.parse_args()

    rng = np.random.default_rng(42)

    model, tokenizer = load(
        MODEL_ID,
        trust_remote_code=False
    )

    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    n_layers = len(model.layers)

    assert n_layers == 28

    configs = [
        ("native_fp16", 16, 32),
        ("metal_fp16", 16, 32),
        ("metal_int8", 8, 16),
        ("metal_int4", 4, 16),
        ("mixed_24", precision_map(24), 16)
    ]

    summary = []
    raw = []

    def run(config, prompt, tokens, profiled):

        name, bits, group = config

        gc.collect()
        mx.clear_cache()

        capacity = (
            prompt.shape[1] + len(tokens)
        )

        if name == "native_fp16":
            caches = [
                KVCache()
                for _ in range(n_layers)
            ]
        else:
            caches = make_metal_cache(
                model,
                capacity,
                bits=bits,
                group_size=group
            )

        records = defaultdict(list)
        latencies = []
        predictions = []

        with metal_qwen_attention():

            logits = last_token_logits(
                model, prompt, caches
            )

            mx.eval(logits)

            for cache in caches:
                if isinstance(cache, MetalQwenCache):
                    cache.enable_fast_decode()

            def decode_step(token):

                start = time.perf_counter()

                output = last_token_logits(
                    model, token, caches
                )

                mx.eval(output)

                latency = elapsed_ms(start)

                prediction = int(
                    mx.argmax(output, axis=-1).item()
                )

                return latency, prediction

            # Warmup before instrumentation.
            for token in tokens[:4]:
                decode_step(token)

            if profiled:
                with component_profiler(records):
                    for token in tokens[4:]:
                        latency, prediction = decode_step(token)

                        latencies.append(latency)
                        predictions.append(prediction)
            else:
                for token in tokens[4:]:
                    latency, prediction = decode_step(token)

                    latencies.append(latency)
                    predictions.append(prediction)

        return latencies, records, predictions

    for context in args.contexts:

        prompt = mx.array(
            rng.integers(
                100,
                10000,
                size=(1, context),
                dtype=np.int32
            )
        )

        tokens = [
            mx.array([[int(t)]], dtype=mx.int32)
            for t in rng.integers(
                100,
                10000,
                size=args.steps + 4
            )
        ]

        mx.eval(prompt, *tokens)

        jobs = []

        for repeat in range(args.repeats):
            for config in configs:
                jobs.append((repeat, config, False))

                if config[0] != "native_fp16":
                    jobs.append((repeat, config, True))

        rng.shuffle(jobs)

        predictions_by_run = {}

        for repeat, config, profiled in jobs:

            name = config[0]

            latencies, records, predictions = run(
                config,
                prompt,
                tokens,
                profiled
            )

            key = (repeat, name)

            if key in predictions_by_run:
                assert predictions_by_run[key] == predictions, (
                    "Profiling changed top-1 predictions"
                )
            else:
                predictions_by_run[key] = predictions

            row = {
                "backend": name,
                "context": context,
                "repeat": repeat,
                "profiled": int(profiled),
                "decode_mean_ms": np.mean(latencies),
                "decode_median_ms": np.median(latencies),
                "decode_p95_ms": np.percentile(latencies, 95),
                "tokens_per_second": 1000 / np.mean(latencies)
            }

            for component in [
                "upstream_kv_dependencies",
                "cache_append",
                "page_metadata",
                "query_dependencies",
                "paged_attention"
            ]:

                values = records.get(component, [])

                row[component + "_ms_per_token"] = (
                    sum(values) / len(latencies)
                    if values else ""
                )

                for index, value in enumerate(values):
                    raw.append({
                        "backend": name,
                        "context": context,
                        "repeat": repeat,
                        "component": component,
                        "sample": index,
                        "latency_ms": value
                    })

            for index, value in enumerate(latencies):
                raw.append({
                    "backend": name,
                    "context": context,
                    "repeat": repeat,
                    "component": (
                        "instrumented_decode"
                        if profiled else "decode"
                    ),
                    "sample": index,
                    "latency_ms": value
                })

            summary.append(row)

            print(
                f"{name:14s} "
                f"context={context:5d} "
                f"profiled={int(profiled)} "
                f"repeat={repeat} "
                f"decode={np.mean(latencies):.3f} ms "
                f"throughput={row['tokens_per_second']:.2f}",
                flush=True
            )

            if profiled:
                for component, values in records.items():
                    print(
                        f"  {component:28s}: "
                        f"{sum(values)/len(latencies):.3f} ms/token",
                        flush=True
                    )

            Path("results").mkdir(exist_ok=True)

            for filename, rows in [
                ("qwen_profile_v3.csv", summary),
                ("qwen_profile_raw_v3.csv", raw)
            ]:
                with open(
                    Path("results") / filename,
                    "w",
                    newline=""
                ) as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=list(rows[0]),
                        lineterminator="\n"
                    )

                    writer.writeheader()
                    writer.writerows(rows)

    print("\nProfiling completed")


if __name__ == "__main__":
    main()
