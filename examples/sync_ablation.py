"""Decoder synchronization ablation."""

import csv
import gc
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

from mtk.model import Decoder, ModelConfig
from mtk.dispatch import AttentionDispatcher


MODES = {
    "baseline": (True, True),
    "lazy": (True, False),
    "trusted": (False, True),
    "trusted_lazy": (False, False),
}


def evaluate(
    model, prompt, tokens,
    backend, mode, dispatcher
):
    gc.collect()
    mx.clear_cache()

    caches = model.new_cache(backend)

    # Prefill retains full validation.
    logits = model(
        prompt, caches,
        backend=backend,
        dispatcher=dispatcher
    )

    mx.eval(logits)

    validate, eager = MODES[mode]

    for cache in caches:
        cache.validate_values = validate
        cache.eager_updates = eager

    context = prompt.shape[1]
    latencies = []
    outputs = []

    for step in range(tokens.shape[1]):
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
            (time.perf_counter()-start)*1000
        )

        outputs.append(
            np.array(logits).astype(np.float32)
        )

    outputs = np.concatenate(outputs, axis=1)

    assert np.isfinite(outputs).all()

    return np.array(latencies), outputs


def main():
    rng = np.random.default_rng(42)

    dispatcher = AttentionDispatcher(
        "results/cooperative_gqa.csv"
    )

    records = []
    raw = []

    for context in (512, 4096, 8192):
        mx.random.seed(42)

        cfg = ModelConfig(
            layers=4,
            max_length=context+64
        )

        model = Decoder(cfg)
        model.set_dtype(mx.float16)
        mx.eval(model.parameters())

        prompt = mx.random.randint(
            0, cfg.vocab_size, (1, context)
        )

        tokens = mx.random.randint(
            0, cfg.vocab_size, (1, 64)
        )

        mx.eval(prompt, tokens)

        for backend in ("fp16", "int8", "int4"):
            print(
                f"\nContext {context} | {backend}",
                flush=True
            )

            # Warm up and establish numerical reference.
            _, reference = evaluate(
                model, prompt, tokens,
                backend, "baseline", dispatcher
            )

            for mode in MODES:
                evaluate(
                    model, prompt, tokens[:, :4],
                    backend, mode, dispatcher
                )

            measurements = {
                mode: [] for mode in MODES
            }

            for repeat in range(3):
                for mode in rng.permutation(
                    list(MODES)
                ):
                    latencies, outputs = evaluate(
                        model, prompt, tokens,
                        backend, mode, dispatcher
                    )

                    np.testing.assert_allclose(
                        outputs,
                        reference,
                        atol=0.005,
                        rtol=0.005
                    )

                    measurements[mode].extend(
                        latencies.tolist()
                    )

                    for step, latency in enumerate(
                        latencies
                    ):
                        raw.append({
                            "context": context,
                            "backend": backend,
                            "mode": mode,
                            "repeat": repeat,
                            "step": step,
                            "latency_ms": latency,
                        })

            baseline = np.median(
                measurements["baseline"]
            )

            for mode, values in measurements.items():
                median = np.median(values)
                p95 = np.percentile(values, 95)
                tps = 1000 / np.mean(values)

                row = {
                    "context": context,
                    "backend": backend,
                    "mode": mode,
                    "median_ms": float(median),
                    "p95_ms": float(p95),
                    "tokens_per_second": float(tps),
                    "speedup": float(baseline/median),
                }

                records.append(row)

                print(
                    f"{mode:14} | "
                    f"{median:.3f} ms | "
                    f"P95 {p95:.3f} ms | "
                    f"{tps:.2f} tok/s | "
                    f"{baseline/median:.2f}x",
                    flush=True
                )

            for filename, rows in (
                ("sync_ablation.csv", records),
                ("sync_ablation_raw.csv", raw),
            ):
                path = Path("results") / filename

                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=rows[0].keys()
                    )
                    writer.writeheader()
                    writer.writerows(rows)

        del model
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
