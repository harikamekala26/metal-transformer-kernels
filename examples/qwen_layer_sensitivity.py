"""Measure layer-wise KV quantization sensitivity."""

import csv
import gc
from pathlib import Path

import numpy as np
import mlx.core as mx

from mlx_lm import load
from mlx_lm.models.cache import KVCache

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

N = len(model.layers)

prompt = (
    "Transformer inference uses key-value caching "
    "to avoid recomputing previously processed tokens. "
) * 32

tokens = mx.array([tokenizer.encode(prompt)])
context = tokens.shape[1]


def evaluate(caches, continuation=None):

    out = model(tokens, cache=caches)[:, -1, :]
    mx.eval(out)

    for c in caches:
        if hasattr(c, "enable_fast_decode"):
            c.enable_fast_decode()

    outputs = []
    generated = []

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


def measure(reference, out):

    l2 = (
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

    return {
        "relative_l2": float(np.mean(l2)),
        "cosine": float(np.mean(cosine)),
        "agreement": float(agreement)
    }


def run_config(precisions, continuation):

    caches = make_metal_cache(
        model,
        context + STEPS,
        bits=precisions,
        group_size=16
    )

    out, _, memory = evaluate(
        caches, continuation
    )

    del caches
    gc.collect()
    mx.clear_cache()

    return out, memory


def save(filename, rows):

    with Path("results", filename).open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


native = [KVCache() for _ in range(N)]

reference, continuation, _ = evaluate(native)

del native
gc.collect()
mx.clear_cache()

rows = []

with metal_qwen_attention():

    baseline, memory = run_config(
        [8] * N, continuation
    )

    base = measure(reference, baseline)

    print(
        "\nINT8 baseline:", base,
        "KV MiB:", memory,
        flush=True
    )

    for layer in range(N):

        precisions = [8] * N
        precisions[layer] = 4

        out, memory = run_config(
            precisions, continuation
        )

        m = measure(reference, out)

        row = {
            "layer": layer,
            **m,
            "incremental_l2":
                m["relative_l2"]
                - base["relative_l2"],
            "kv_mib": memory
        }

        rows.append(row)

        print(
            f"Layer {layer:02d} | "
            f"L2 {m['relative_l2']:.5f} | "
            f"Agreement {m['agreement']:.2%} | "
            f"Delta {row['incremental_l2']:+.5f}",
            flush=True
        )

        save(
            "qwen_layer_sensitivity.csv",
            rows
        )

    ranked = sorted(
        rows,
        key=lambda r: r["incremental_l2"]
    )

    print("\nLeast sensitive layers:")

    print([r["layer"] for r in ranked])

    mixed = []

    for count in (0, 4, 8, 12, 16, 20, 24, 28):

        precisions = [8] * N

        for r in ranked[:count]:
            precisions[r["layer"]] = 4

        out, memory = run_config(
            precisions, continuation
        )

        m = measure(reference, out)

        row = {
            "int4_layers": count,
            "int8_layers": N-count,
            **m,
            "kv_mib": memory,
            "precision_map": ":".join(
                map(str, precisions)
            )
        }

        mixed.append(row)

        print(
            f"INT4 layers {count:02d} | "
            f"L2 {m['relative_l2']:.5f} | "
            f"Cosine {m['cosine']:.5f} | "
            f"Agreement {m['agreement']:.2%} | "
            f"KV {memory:.3f} MiB",
            flush=True
        )

        save(
            "qwen_mixed_precision.csv",
            mixed
        )

print("\nLayer sensitivity completed")
