"""Held-out pretrained Qwen quality and performance evaluation."""

import argparse
from mtk.asymmetric_reference import AsymmetricReferenceCache
import csv
import gc
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

from datasets import load_dataset
from mlx_lm import load
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from mtk.qwen_adapter import (
    make_metal_cache,
    metal_qwen_attention
)

from mtk.qwen_forward import last_token_logits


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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--contexts", nargs="+",
        type=int, default=[512, 4096]
    )

    parser.add_argument(
        "--steps", type=int, default=128
    )

    parser.add_argument(
        "--windows", type=int, default=2
    )

    args = parser.parse_args()

    rng = np.random.default_rng(42)

    model, tokenizer = load(
        MODEL_ID,
        trust_remote_code=False
    )

    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    n = len(model.layers)
    assert n == 28

    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test"
    )

    text = "\n".join(
        row["text"] for row in dataset
        if row["text"].strip()
    )

    corpus = tokenizer.encode(text)

    configs = [
        ("native_fp16", "native", 16, 16),
        *[
            (
                f"k8g{kg}_v4g{vg}",
                "asymmetric",
                (8, 4),
                (kg, vg)
            )
            for kg in (8, 16, 32, 64)
            for vg in (16, 32, 64, 128)
        ],
        (
            "mixed_24",
            "metal",
            precision_map(24),
            16
        )
    ]


    def create_cache(config, capacity):

        _, backend, bits, group = config

        if backend == "asymmetric":

            kb, vb = bits

            return [
                AsymmetricReferenceCache(
                    kb, vb, group[0],
                    value_group_size=group[1]
                )
                for _ in range(n)
            ]

        if backend == "native":
            return [KVCache() for _ in range(n)]

        return make_metal_cache(
            model,
            capacity,
            bits=bits,
            group_size=group
        )

    def evaluate(config, prompt, targets):

        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()

        context = prompt.shape[1]
        steps = len(targets)

        caches = create_cache(
            config, context + steps
        )

        start = time.perf_counter()

        out = last_token_logits(
            model, prompt, caches
        )

        mx.eval(out)

        _, backend, bits, group = config

        if backend == "native" and bits != 16:

            caches = [
                c.to_quantized(
                    group_size=group,
                    bits=bits
                )
                for c in caches
            ]

            arrays = []

            for c in caches:
                arrays.extend(c.keys)
                arrays.extend(c.values)

            mx.eval(*arrays)

            del arrays

        prefill_ms = (
            time.perf_counter() - start
        ) * 1000

        for cache in caches:
            if hasattr(cache, "enable_fast_decode"):
                cache.enable_fast_decode()

        losses = []
        predictions = []
        latencies = []

        for i, target in enumerate(targets):

            logits = np.array(
                out
            ).astype(np.float32).ravel()

            assert np.isfinite(logits).all()

            maximum = float(np.max(logits))

            logsumexp = maximum + np.log(
                np.exp(logits - maximum).sum(
                    dtype=np.float64
                )
            )

            losses.append(
                float(logsumexp - logits[target])
            )

            predictions.append(
                int(np.argmax(logits))
            )

            if i == steps - 1:
                break

            token = mx.array([[int(target)]], dtype=mx.int32)
            mx.eval(token)

            start = time.perf_counter()

            out = last_token_logits(
                model, token, caches
            )

            mx.eval(out)

            latencies.append(
                (time.perf_counter()-start)*1000
            )

        memory = sum(
            c.nbytes for c in caches
        ) / 2**20

        estimated_memory = sum(
            c.estimated_compressed_nbytes
            if hasattr(c, "estimated_compressed_nbytes")
            else c.nbytes
            for c in caches
        ) / 2**20

        peak = mx.get_peak_memory() / 2**30

        result = {
            "prefill_ms": prefill_ms,
            "mean_nll": float(np.mean(losses)),
            "perplexity": float(
                np.exp(np.mean(losses))
            ),
            "accuracy": float(
                np.mean(
                    np.array(predictions) == targets
                )
            ),
            "decode_ms": float(
                np.median(latencies)
            ),
            "p95_ms": float(
                np.percentile(latencies, 95)
            ),
            "tokens_per_second": float(
                1000 / np.mean(latencies)
            ),
            "kv_mib": memory,
            "estimated_kv_mib": estimated_memory,
            "peak_gib": peak
        }

        del caches, out

        return result, predictions, losses, latencies

    rows = []
    raw = []

    def save(filename, records):
        with Path("results", filename).open(
            "w", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=records[0].keys()
            )
            writer.writeheader()
            writer.writerows(records)

    with metal_qwen_attention():

        for context in args.contexts:

            for window in range(args.windows):

                offset = 100000 + window * 20000

                segment = corpus[
                    offset:
                    offset + context + args.steps
                ]

                assert len(segment) == (
                    context + args.steps
                )

                prompt = mx.array([
                    segment[:context]
                ])

                targets = np.array(
                    segment[context:],
                    dtype=np.int64
                )

                mx.eval(prompt)

                print(
                    f"\nContext {context} | "
                    f"Window {window}",
                    flush=True
                )

                # Warm up every backend.
                for config in configs:
                    evaluate(
                        config,
                        prompt[:, :128],
                        targets[:4]
                    )

                measurements = {}

                # Randomized execution order.
                for idx in rng.permutation(len(configs)):

                    config = configs[idx]
                    name = config[0]

                    measurements[name] = evaluate(
                        config, prompt, targets
                    )

                ref = measurements["native_fp16"]

                for config in configs:

                    name = config[0]

                    result, predictions, losses, latency = (
                        measurements[name]
                    )

                    agreement = np.mean(
                        np.array(predictions)
                        == np.array(ref[1])
                    )

                    row = {
                        "backend": name,
                        "context": context,
                        "window": window,
                        "scored_tokens": len(targets),
                        **result,
                        "agreement_vs_fp16":
                            float(agreement),
                        "ppl_change_pct": float(
                            100 * (
                                result["perplexity"]
                                / ref[0]["perplexity"] - 1
                            )
                        )
                    }

                    rows.append(row)

                    for step, loss in enumerate(losses):
                        raw.append({
                            "backend": name,
                            "context": context,
                            "window": window,
                            "step": step,
                            "nll": loss,
                            "target": int(targets[step]),
                            "prediction": predictions[step],
                            "latency_ms": (
                                latency[step-1]
                                if step > 0 else ""
                            )
                        })

                    print(
                        f"{name:14} | "
                        f"PPL {result['perplexity']:.3f} | "
                        f"Agreement {agreement:.2%} | "
                        f"{result['tokens_per_second']:.2f} tok/s | "
                        f"Estimated KV {result['estimated_kv_mib']:.2f} MiB",
                        flush=True
                    )

                save("qwen_group_sensitivity.csv", rows)
                save("qwen_group_sensitivity_raw.csv", raw)

    print("\nEvaluation completed")


if __name__ == "__main__":
    main()
