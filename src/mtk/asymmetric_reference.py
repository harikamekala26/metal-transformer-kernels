"""Reference simulation of independent K/V precision."""

import mlx.core as mx

from mlx_lm.models.cache import KVCache
from .fused_quant import encode


def quantize_dequantize(x, bits, group_size=16):

    if bits == 16:
        return x.astype(mx.float16)

    if bits not in (4, 8):
        raise ValueError("Unsupported precision")

    payload, scales = encode(
        x, bits, group_size
    )

    if bits == 4:

        low = (payload & 15).astype(mx.int16)
        high = (payload >> 4).astype(mx.int16)

        low = mx.where(low >= 8, low - 16, low)
        high = mx.where(high >= 8, high - 16, high)

        q = mx.stack(
            [low, high], axis=-1
        ).reshape(x.shape)

    else:

        q = payload

    q = q.astype(mx.float32).reshape(
        *x.shape[:-1], -1, group_size
    )

    result = (
        q * scales[..., None].astype(mx.float32)
    )

    return result.reshape(x.shape).astype(mx.float16)


class AsymmetricReferenceCache(KVCache):

    def __init__(
        self,
        key_bits=8,
        value_bits=4,
        group_size=16,
        value_group_size=None
    ):

        super().__init__()

        if key_bits not in (4, 8, 16):
            raise ValueError("Invalid key precision")

        if value_bits not in (4, 8, 16):
            raise ValueError("Invalid value precision")

        self.key_bits = key_bits
        self.value_bits = value_bits
        self.group_size = group_size
        self.value_group_size = (
            group_size
            if value_group_size is None
            else value_group_size
        )

    def update_and_fetch(self, keys, values):

        prefill = self.offset == 0

        k = quantize_dequantize(
            keys,
            self.key_bits,
            self.group_size
        )

        v = quantize_dequantize(
            values,
            self.value_bits,
            self.value_group_size
        )

        stored_k, stored_v = super().update_and_fetch(
            k, v
        )

        # Match the existing Metal adapter:
        # FP16 attention during initial prefill,
        # quantized cache during subsequent decoding.

        if prefill:
            return keys, values

        return stored_k, stored_v

    @property
    def estimated_compressed_nbytes(self):

        if self.keys is None:
            return 0

        elements = self.keys.size

        payload = (
            elements
            * (self.key_bits + self.value_bits)
            // 8
        )

        scales = 0

        if self.key_bits < 16:
            scales += (
                elements // self.group_size * 2
            )

        if self.value_bits < 16:
            scales += (
                elements // self.value_group_size * 2
            )

        return payload + scales
