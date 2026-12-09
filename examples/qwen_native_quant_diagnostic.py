"""Isolate native MLX quantization timing and quality."""

import gc
import time

import numpy as np
import mlx.core as mx

from datasets import load_dataset
from mlx_lm import load
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from mtk.qwen_forward import last_token_logits


model, tokenizer = load(
    "Qwen/Qwen2.5-1.5B-Instruct",
    trust_remote_code=False
)

model.set_dtype(mx.float16)
mx.eval(model.parameters())

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    split="test"
)

text = "\n".join(
    row["text"] for row in dataset
    if row["text"].strip()
)

tokens = tokenizer.encode(text)

n_layers = len(model.layers)


def evaluate(context, bits, group, mode):

    gc.collect()
    mx.clear_cache()

    prompt = mx.array(
        [tokens[:context]],
        dtype=mx.int32
    )

    targets = tokens[context:context + 128]

    if mode == "quantized_prefill":

        caches = [
            QuantizedKVCache(
                group_size=group,
                bits=bits
            )
            for _ in range(n_layers)
        ]

    else:

        caches = [
            KVCache()
            for _ in range(n_layers)
        ]

    start = time.perf_counter()

    logits = last_token_logits(
        model, prompt, caches
    )

    mx.eval(logits)

    prefill_ms = (
        time.perf_counter() - start
    ) * 1000

    conversion_ms = 0.0

    if mode == "fp16_then_quantize":

        start = time.perf_counter()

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

        conversion_ms = (
            time.perf_counter() - start
        ) * 1000

    assert all(
        c.offset == context
        for c in caches
    )

    losses = []
    predictions = []
    latencies = []

    for i, target in enumerate(targets):

        target = int(target)

        x = np.array(
            logits
        ).astype(np.float64).reshape(-1)

        assert np.isfinite(x).all()

        maximum = np.max(x)

        logsumexp = (
            maximum
            + np.log(
                np.exp(x - maximum).sum()
            )
        )

        losses.append(
            logsumexp - x[target]
        )

        predictions.append(
            int(np.argmax(x))
        )

        if i == len(targets) - 1:
            break

        token = mx.array(
            [[target]],
            dtype=mx.int32
        )

        start = time.perf_counter()

        logits = last_token_logits(
            model, token, caches
        )

        mx.eval(logits)

        latencies.append(
            (time.perf_counter() - start)
            * 1000
        )

    assert all(
        c.offset == context + len(targets) - 1
        for c in caches
    )

    result = {
        "ppl": float(np.exp(np.mean(losses))),
        "predictions": np.array(predictions),
        "kv_mib": sum(
            c.nbytes for c in caches
        ) / 2**20,
        "prefill_ms": prefill_ms,
        "conversion_ms": conversion_ms,
        "throughput": 1000 / np.mean(latencies)
    }

    del caches, logits

    return result


for context in (512, 4096):

    print(
        f"\nContext {context}",
        flush=True
    )

    reference = evaluate(
        context, 16, 32, "fp16"
    )

    print(
        f"FP16 baseline | "
        f"PPL {reference['ppl']:.4f} | "
        f"{reference['throughput']:.2f} tok/s",
        flush=True
    )

    for bits in (8, 4):

        for group in (32, 64):

            for mode in (
                "quantized_prefill",
                "fp16_then_quantize"
            ):

                result = evaluate(
                    context,
                    bits,
                    group,
                    mode
                )

                agreement = np.mean(
                    result["predictions"]
                    == reference["predictions"]
                )

                print(
                    f"INT{bits} G{group} | "
                    f"{mode:20} | "
                    f"PPL {result['ppl']:.4f} | "
                    f"Agreement {agreement:.2%} | "
                    f"KV {result['kv_mib']:.2f} MiB | "
                    f"Prefill {result['prefill_ms']:.2f} ms | "
                    f"Conversion {result['conversion_ms']:.2f} ms | "
                    f"{result['throughput']:.2f} tok/s",
                    flush=True
                )

print("\nNative quantization diagnostic completed")
