from mtk.stable_dispatch import StableQwenDispatcher

"""Pretrained Qwen integration with resident Metal KV caches."""

from contextlib import contextmanager

import mlx.core as mx

from mlx_lm.models import qwen2
from mlx_lm.models.cache import create_attention_mask

from .device_cache import ResidentPagedCache
from .qwen_dispatch import QwenDispatcher


class MetalQwenCache:

    def __init__(
        self,
        max_length,
        bits=16,
        dispatcher=None,
        group_size=32
    ):
        self.resident = ResidentPagedCache(
            batch_size=1,
            kv_heads=2,
            head_dim=128,
            max_length=max_length,
            page_size=64,
            bits=bits,
            group_size=group_size
        )

        self.dispatcher = (
            dispatcher
            if dispatcher is not None
            else StableQwenDispatcher()
        )

    @property
    def offset(self):
        return int(self.resident.lengths[0])

    def size(self):
        return self.offset

    def empty(self):
        return self.offset == 0

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(
            *args,
            offset=self.offset,
            **kwargs
        )

    def enable_fast_decode(self):
        self.resident.validate_values = False
        self.resident.eager_updates = False

    @property
    def nbytes(self):

        c = self.resident

        return sum(
            x.nbytes for x in (
                c.keys,
                c.values,
                c.key_scales,
                c.value_scales,
                c.table,
                c.lengths
            )
        )



class AsymmetricMetalQwenCache(MetalQwenCache):
    """Qwen cache with physically compressed independent K/V."""

    def __init__(
        self,
        max_length,
        dispatcher=None,
        key_bits=8,
        value_bits=4,
        key_group_size=16,
        value_group_size=16
    ):
        from .asymmetric_cache import AsymmetricPagedCache
        from .asymmetric_dispatch import AsymmetricDispatcher

        self.resident = AsymmetricPagedCache(
            batch_size=1,
            kv_heads=2,
            head_dim=128,
            max_length=max_length,
            page_size=64,
            key_bits=key_bits,
            value_bits=value_bits,
            key_group_size=key_group_size,
            value_group_size=value_group_size
        )

        self.dispatcher = (
            dispatcher
            if dispatcher is not None
            else AsymmetricDispatcher()
        )


def make_asymmetric_cache(
    model,
    max_length,
    enabled=True
):
    from .asymmetric_dispatch import AsymmetricDispatcher

    if len(model.layers) != 28:
        raise ValueError("Expected Qwen2.5-1.5B architecture")

    dispatcher = AsymmetricDispatcher(enabled=enabled)

    return [
        AsymmetricMetalQwenCache(
            max_length=max_length,
            dispatcher=dispatcher
        )
        for _ in model.layers
    ]


def make_metal_cache(
    model,
    max_length,
    bits=16,
    group_size=32
):
    dispatcher = StableQwenDispatcher()
    n = len(model.layers)

    precisions = (
        [bits] * n
        if isinstance(bits, int)
        else list(bits)
    )

    groups = (
        [group_size] * n
        if isinstance(group_size, int)
        else list(group_size)
    )

    if len(precisions) != n or len(groups) != n:
        raise ValueError(
            "Expected one configuration per layer"
        )

    if any(b not in (4, 8, 16) for b in precisions):
        raise ValueError("Unsupported precision")

    return [
        MetalQwenCache(
            max_length=max_length,
            bits=b,
            dispatcher=dispatcher,
            group_size=g
        )
        for b, g in zip(precisions, groups)
    ]


@contextmanager
def metal_qwen_attention():

    original = qwen2.Attention.__call__

    def forward(self, x, mask=None, cache=None):

        if not isinstance(cache, MetalQwenCache):
            return original(
                self, x,
                mask=mask,
                cache=cache
            )

        B, L, D = x.shape
        offset = cache.offset

        if B != 1:
            raise ValueError(
                "Only batch size 1 is supported"
            )

        if offset and L > 1:
            raise ValueError(
                "Chunked prefill is not supported"
            )

        if offset and mask is not None:
            raise ValueError(
                "Custom Metal decode requires an unmasked KV cache"
            )

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(
            B, L, self.n_heads, -1
        ).transpose(0, 2, 1, 3)

        k = k.reshape(
            B, L, self.n_kv_heads, -1
        ).transpose(0, 2, 1, 3)

        v = v.reshape(
            B, L, self.n_kv_heads, -1
        ).transpose(0, 2, 1, 3)

        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        cache.resident.append(
            0,
            k[0].transpose(1, 0, 2),
            v[0].transpose(1, 0, 2)
        )

        if offset == 0:

            out = mx.fast.scaled_dot_product_attention(
                q, k, v,
                scale=self.scale,
                mask=mask
            )

        else:

            out = cache.dispatcher(
                q,
                cache.resident.to_device()
            )

        out = out.transpose(
            0, 2, 1, 3
        ).reshape(B, L, -1)

        return self.o_proj(out)

    qwen2.Attention.__call__ = forward

    try:
        yield
    finally:
        qwen2.Attention.__call__ = original
