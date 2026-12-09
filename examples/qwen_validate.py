"""Validate custom Metal attention on pretrained Qwen."""

import numpy as np
import mlx.core as mx

from mlx_lm import load
from mlx_lm.models.cache import KVCache

from mtk.qwen_adapter import (
    make_metal_cache,
    metal_qwen_attention
)


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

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

tokens = tokenizer.encode(prompt)
tokens = mx.array([tokens])

context = tokens.shape[1]
steps = 32

print("Prompt tokens:", context)

native = [
    KVCache()
    for _ in model.layers
]

with metal_qwen_attention():

    caches = {
        bits: make_metal_cache(
            model,
            context + steps,
            bits=bits
        )
        for bits in (16, 8, 4)
    }

    reference = model(
        tokens, cache=native
    )[:, -1, :]

    mx.eval(reference)

    print("\n=== PREFILL VALIDATION ===")

    for bits, cache in caches.items():

        out = model(
            tokens, cache=cache
        )[:, -1, :]

        mx.eval(out)

        a = np.array(reference).astype(np.float32)
        b = np.array(out).astype(np.float32)

        np.testing.assert_allclose(
            a, b,
            atol=0.01,
            rtol=0.01
        )

        print(f"FP{bits} cache" if bits == 16
              else f"INT{bits} cache",
              "prefill passed")

        for layer in cache:
            layer.enable_fast_decode()

    metrics = {
        bits: {
            "relative_l2": [],
            "cosine": [],
            "agreement": []
        }
        for bits in caches
    }

    generated = []

    for step in range(steps):

        token = mx.argmax(
            reference,
            axis=-1,
            keepdims=True
        )

        generated.append(int(token.item()))

        reference = model(
            token,
            cache=native
        )[:, -1, :]

        mx.eval(reference)

        a = np.array(
            reference
        ).astype(np.float32).ravel()

        for bits, cache in caches.items():

            out = model(
                token,
                cache=cache
            )[:, -1, :]

            mx.eval(out)

            b = np.array(
                out
            ).astype(np.float32).ravel()

            assert np.isfinite(b).all()

            relative_l2 = (
                np.linalg.norm(a-b)
                / max(np.linalg.norm(a), 1e-12)
            )

            cosine = (
                np.dot(a, b)
                / max(
                    np.linalg.norm(a)
                    * np.linalg.norm(b),
                    1e-12
                )
            )

            metrics[bits]["relative_l2"].append(
                relative_l2
            )

            metrics[bits]["cosine"].append(
                cosine
            )

            metrics[bits]["agreement"].append(
                int(np.argmax(a) == np.argmax(b))
            )

        print(
            f"Validated step {step+1}/{steps}",
            flush=True
        )

    print("\n=== DECODE VALIDATION ===")

    for bits, m in metrics.items():

        memory = sum(
            c.nbytes for c in caches[bits]
        ) / 2**20

        print(f"\nPrecision: {bits}")
        print(
            "Mean relative L2:",
            np.mean(m["relative_l2"])
        )
        print(
            "Max relative L2:",
            np.max(m["relative_l2"])
        )
        print(
            "Mean cosine:",
            np.mean(m["cosine"])
        )
        print(
            "Top-1 agreement:",
            np.mean(m["agreement"])
        )
        print("KV storage MiB:", memory)

        assert all(
            c.offset == context + steps
            for c in caches[bits]
        )

    print("\nReference continuation:")
    print(tokenizer.decode(generated))

print("\nPretrained validation completed")
