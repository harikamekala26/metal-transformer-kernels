"""Pretrained KV quantization sensitivity analysis."""

import csv
import gc
from pathlib import Path

import numpy as np
import mlx.core as mx

from mlx_lm import load
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from mtk.qwen_adapter import (
    make_metal_cache,
    metal_qwen_attention
)


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
STEPS = 32

model, tokenizer = load(
    MODEL_ID,
    trust_remote_code=False
)

model.set_dtype(mx.float16)
mx.eval(model.parameters())

prompt = (
    "Transformer inference uses key-value caching "
    "to avoid recomputing previously processed tokens. "
) * 32

tokens = mx.array([tokenizer.encode(prompt)])
context = tokens.shape[1]

print("Context:", context, flush=True)


def evaluate(caches, continuation=None):

    out = model(tokens, cache=caches)[:, -1, :]
    mx.eval(out)

    for cache in caches:
        if hasattr(cache, "enable_fast_decode"):
            cache.enable_fast_decode()

    generated = []
    outputs = []

    for step in range(STEPS):

        if continuation is None:
            token = mx.argmax(
                out, axis=-1, keepdims=True
            )
        else:
            token = mx.array(
                [[continuation[step]]]
            )

        generated.append(int(token.item()))

        out = model(
            token, cache=caches
        )[:, -1, :]

        mx.eval(out)

        a = np.array(out).astype(
            np.float32
        ).ravel()

        assert np.isfinite(a).all()

        outputs.append(a)

    memory = sum(
        c.nbytes for c in caches
    ) / 2**20

    return np.stack(outputs), generated, memory


reference_cache = [
    KVCache() for _ in model.layers
]

reference, continuation, ref_memory = evaluate(
    reference_cache
)

del reference_cache
gc.collect()
mx.clear_cache()

print("Reference completed", flush=True)

configs = []

for bits in (8, 4):
    for group in (32, 64):
        configs.append(("native", bits, group))

for bits in (8, 4):
    for group in (16, 32, 64):
        configs.append(("metal", bits, group))

results = []

with metal_qwen_attention():

    for backend, bits, group in configs:

        print(
            f"\n{backend} | INT{bits} | Group {group}",
            flush=True
        )

        if backend == "native":

            caches = [
                QuantizedKVCache(
                    group_size=group,
                    bits=bits
                )
                for _ in model.layers
            ]

        else:

            caches = make_metal_cache(
                model,
                context + STEPS,
                bits=bits,
                group_size=group
            )

        out, _, memory = evaluate(
            caches, continuation
        )

        relative_l2 = (
            np.linalg.norm(reference-out, axis=1)
            / np.maximum(
                np.linalg.norm(reference, axis=1),
                1e-12
            )
        )

        cosine = (
            np.sum(reference*out, axis=1)
            / np.maximum(
                np.linalg.norm(reference, axis=1)
                * np.linalg.norm(out, axis=1),
                1e-12
            )
        )

        agreement = np.mean(
            np.argmax(reference, axis=1)
            == np.argmax(out, axis=1)
        )

        row = {
            "backend": backend,
            "bits": bits,
            "group_size": group,
            "context": context,
            "steps": STEPS,
            "mean_relative_l2": float(
                np.mean(relative_l2)
            ),
            "max_relative_l2": float(
                np.max(relative_l2)
            ),
            "mean_cosine": float(
                np.mean(cosine)
            ),
            "top1_agreement": float(agreement),
            "kv_mib": float(memory),
            "compression_vs_native": float(
                ref_memory / memory
            )
        }

        results.append(row)

        print(
            f"L2: {row['mean_relative_l2']:.6f}"
        )

        print(
            f"Cosine: {row['mean_cosine']:.6f}"
        )

        print(
            f"Agreement: {agreement*100:.2f}%"
        )

        print(f"KV: {memory:.3f} MiB")

        with Path(
            "results/qwen_quant_sensitivity.csv"
        ).open("w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        del caches, out
        gc.collect()
        mx.clear_cache()

print("\nQuantization sensitivity completed")
