"""Isolate tiling and vector-width effects on pretrained INT4."""

import csv
import gc
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm import load

from mtk.qwen_adapter import (
    make_metal_cache,
    metal_qwen_attention
)

from mtk.qwen_dispatch import TiledAttentionConfig
from mtk.paged import paged_attention
from mtk.qwen_forward import last_token_logits


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

CONTEXT = 4096
STEPS = 20

CONFIGS = {
    "legacy": (16, 2, 1),
    "tile_only": (16, 2, 4),
    "width_only": (16, 4, 1),
    "width_and_tile": (16, 4, 4),
    "larger_tile": (16, 2, 8)
}


class FixedDispatcher:

    def __init__(self, splits, width, tile):

        self.config = TiledAttentionConfig(
            True, splits, width, tile
        )

    def select(self, q, cache):
        return self.config

    def __call__(self, q, cache):

        c = self.config

        return paged_attention(
            q,
            cache,
            splits=c.splits,
            vector_width=c.vector_width,
            cooperative=c.cooperative,
            tile=c.tile
        )


rng = np.random.default_rng(42)

print("Loading pretrained model", flush=True)

model, tokenizer = load(MODEL)

model.set_dtype(mx.float16)

mx.eval(model.parameters())

prompt = mx.array(
    rng.integers(
        100, 10000,
        size=(1, CONTEXT),
        dtype=np.int32
    )
)

targets = rng.integers(
    100, 10000,
    size=STEPS,
    dtype=np.int32
)

mx.eval(prompt)

results = {}
summary = []
raw = []


def run(name, config, fast_decode):

    gc.collect()
    mx.clear_cache()

    caches = make_metal_cache(
        model,
        max_length=CONTEXT + STEPS,
        bits=4,
        group_size=16
    )

    dispatcher = FixedDispatcher(*config)

    for cache in caches:
        cache.dispatcher = dispatcher

    logits = last_token_logits(
        model,
        prompt,
        cache=caches
    )

    mx.eval(logits)

    prefill = np.array(
        logits.astype(mx.float32)
    )

    if fast_decode:

        for cache in caches:
            cache.enable_fast_decode()

    outputs = []
    latencies = []

    for step, token in enumerate(targets):

        x = mx.array(
            [[int(token)]],
            dtype=mx.int32
        )

        mx.eval(x)

        start = time.perf_counter()

        logits = last_token_logits(
            model,
            x,
            cache=caches
        )

        mx.eval(logits)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        values = np.array(
            logits.astype(mx.float32)
        )

        assert np.isfinite(values).all()

        outputs.append(values)

        latencies.append(elapsed)

    return (
        prefill,
        np.concatenate(outputs, axis=0),
        np.array(latencies)
    )


def compare(a, b):

    relative_l2 = (
        np.linalg.norm(a - b, axis=-1)
        / np.maximum(
            np.linalg.norm(a, axis=-1),
            1e-12
        )
    )

    agreement = (
        np.argmax(a, axis=-1)
        == np.argmax(b, axis=-1)
    )

    return relative_l2, agreement


with metal_qwen_attention():

    for fast_decode in [False, True]:

        mode = (
            "trusted_lazy"
            if fast_decode
            else "safe"
        )

        print(
            f"\n=== MODE: {mode} ===",
            flush=True
        )

        # Repeat legacy to detect nondeterminism.
        jobs = list(CONFIGS.items()) + [
            ("legacy_repeat", CONFIGS["legacy"])
        ]

        for name, config in jobs:

            print(
                f"Running {name}: {config}",
                flush=True
            )

            results[(mode, name)] = run(
                name,
                config,
                fast_decode
            )

        base_prefill, base, _ = results[
            (mode, "legacy")
        ]

        for name, _ in jobs:

            prefill, values, latency = results[
                (mode, name)
            ]

            prefill_l2, _ = compare(
                base_prefill,
                prefill
            )

            rel, agreement = compare(
                base,
                values
            )

            row = {
                "mode": mode,
                "configuration": name,
                "prefill_relative_l2": float(
                    np.max(prefill_l2)
                ),
                "first_step_l2": float(rel[0]),
                "mean_relative_l2": float(
                    np.mean(rel)
                ),
                "max_relative_l2": float(
                    np.max(rel)
                ),
                "top1_agreement": float(
                    np.mean(agreement)
                ),
                "median_ms": float(
                    np.median(latency[4:])
                ),
                "tokens_per_second": float(
                    1000 / np.mean(latency[4:])
                )
            }

            summary.append(row)

            print(
                f"{name:18s} "
                f"prefill={row['prefill_relative_l2']:.8f} "
                f"first={row['first_step_l2']:.8f} "
                f"mean={row['mean_relative_l2']:.8f} "
                f"max={row['max_relative_l2']:.8f} "
                f"agreement={row['top1_agreement']:.4f} "
                f"tps={row['tokens_per_second']:.3f}",
                flush=True
            )

            for step in range(STEPS):

                raw.append({
                    "mode": mode,
                    "configuration": name,
                    "step": step,
                    "relative_l2": float(rel[step]),
                    "top1_match": int(agreement[step]),
                    "latency_ms": float(latency[step])
                })


print("\n=== SAFE VS TRUSTED-LAZY ===")

for name in CONFIGS:

    _, safe, _ = results[("safe", name)]

    _, lazy, _ = results[
        ("trusted_lazy", name)
    ]

    rel, agreement = compare(safe, lazy)

    print(
        f"{name:18s} "
        f"max_l2={np.max(rel):.8f} "
        f"agreement={np.mean(agreement):.4f}"
    )


Path("results").mkdir(exist_ok=True)

for filename, rows in [
    ("qwen_tiled_numerical_ablation.csv", summary),
    ("qwen_tiled_numerical_ablation_raw.csv", raw)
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

print("\nNumerical ablation completed")
