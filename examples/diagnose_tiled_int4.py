"""Isolate INT4 attention kernel numerical differences."""

import mlx.core as mx
import numpy as np

from mtk.device_cache import ResidentPagedCache
from mtk.paged import paged_attention, unpack_device
from mtk.qwen_dispatch import QwenDispatcher


rng = np.random.default_rng(42)

legacy = QwenDispatcher(enable_tiled=False)
tiled = QwenDispatcher(enable_tiled=True)


def compare(name, a, b):

    a = np.array(a.astype(mx.float32))
    b = np.array(b.astype(mx.float32))

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    rel = (
        np.linalg.norm(a - b)
        / max(np.linalg.norm(b), 1e-12)
    )

    max_abs = np.max(np.abs(a - b))

    print(
        f"  {name:24s} "
        f"relative_L2={rel:.8f} "
        f"max_abs={max_abs:.8f}"
    )

    return rel


for group in [16, 32]:

    for context in [
        4096, 4097, 4111, 4159, 4160, 8193
    ]:

        for scale in [1.0, 4.0]:

            cache = ResidentPagedCache(
                batch_size=1,
                kv_heads=2,
                head_dim=128,
                max_length=context + 64,
                page_size=64,
                bits=4,
                group_size=group
            )

            k = mx.array(
                (
                    rng.standard_normal(
                        (context, 2, 128)
                    ) * scale
                ).astype(np.float16)
            )

            v = mx.array(
                rng.standard_normal(
                    (context, 2, 128)
                ).astype(np.float16)
            )

            cache.append(0, k, v)

            device = cache.to_device()

            q = mx.array(
                (
                    rng.standard_normal(
                        (1, 12, 1, 128)
                    ) * scale
                ).astype(np.float16)
            )

            old_config = legacy.select(q, device)
            new_config = tiled.select(q, device)

            old = legacy(q, device)
            new = tiled(q, device)

            # Hold split count and vector width constant.
            untiled = paged_attention(
                q,
                device,
                splits=new_config.splits,
                vector_width=new_config.vector_width,
                cooperative=True,
                tile=1
            )

            keys, values = unpack_device(device)

            reference = mx.fast.scaled_dot_product_attention(
                q,
                keys,
                values,
                scale=128 ** -0.5
            )

            mx.eval(old, new, untiled, reference)

            print(
                f"\nGroup={group} "
                f"context={context} "
                f"scale={scale}"
            )

            print("  Legacy:", old_config)
            print("  Tiled: ", new_config)

            compare("Legacy vs reference", old, reference)
            compare("Tiled vs reference", new, reference)
            compare("Tiled vs legacy", new, old)
            compare("Tiled vs matched untiled", new, untiled)

            del cache, device, k, v
            del keys, values, old, new, untiled, reference

            mx.clear_cache()

print("\nDiagnostic completed")
