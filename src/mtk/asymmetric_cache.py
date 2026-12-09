"""Physically compressed independent K/V precision cache."""

import mlx.core as mx

from dataclasses import dataclass
from .device_cache import ResidentPagedCache
from .fused_quant import encode


@dataclass(frozen=True)
class AsymmetricDeviceCache:
    keys: object
    values: object
    key_scales: object
    value_scales: object
    table: object
    lengths: object
    head_dim: int
    key_bits: int
    value_bits: int
    key_group_size: int
    value_group_size: int
    longest: int
    linear_pages: bool = False


class AsymmetricPagedCache(ResidentPagedCache):

    def __init__(
        self,
        batch_size,
        kv_heads,
        head_dim,
        max_length,
        page_size=64,
        key_bits=8,
        value_bits=4,
        key_group_size=16,
        value_group_size=16,
        capacity_pages=None
    ):
        for bits, group in (
            (key_bits, key_group_size),
            (value_bits, value_group_size)
        ):
            if (
                bits not in (4, 8, 16)
                or group <= 0
                or (bits < 16 and head_dim % group)
                or (bits == 4 and group % 2)
            ):
                raise ValueError("Invalid KV precision")

        super().__init__(
            batch_size,
            kv_heads,
            head_dim,
            max_length,
            page_size=page_size,
            bits=key_bits,
            group_size=key_group_size,
            capacity_pages=capacity_pages
        )

        self.key_bits = key_bits
        self.value_bits = value_bits
        self.key_group_size = key_group_size
        self.value_group_size = value_group_size

        slab = self.keys.shape[:3]

        dtype = {
            4: mx.uint8,
            8: mx.int8,
            16: mx.float16
        }[value_bits]

        self.values = mx.zeros(
            (*slab, head_dim // (
                2 if value_bits == 4 else 1
            )),
            dtype=dtype
        )

        self.value_scales = mx.zeros(
            (*slab, head_dim // value_group_size)
            if value_bits < 16 else (0,),
            dtype=mx.float16
        )

        mx.eval(self.values, self.value_scales)

    @staticmethod
    def _encode_component(x, bits, group):
        if bits == 16:
            return x.astype(mx.float16), None
        return encode(x, bits, group)

    def append(self, b, k, v):
        if not 0 <= b < len(self.lengths):
            raise IndexError("batch index")

        if (
            k.ndim != 3
            or k.shape != v.shape
            or k.shape[1:] != (
                self.kv_heads, self.head_dim
            )
        ):
            raise ValueError("Invalid KV shape")

        start = int(self.lengths[b])
        end = start + k.shape[0]
        p = self.page_size

        first = (start + p - 1) // p
        last = (end + p - 1) // p

        if (
            end > self.max_length
            or last - first > len(self.free)
        ):
            raise BufferError("Cache capacity exceeded")

        if end == start:
            return

        if self.validate_values:
            valid = (
                mx.all(mx.isfinite(k) & (mx.abs(k) <= 65504))
                & mx.all(mx.isfinite(v) & (mx.abs(v) <= 65504))
            )

            if not bool(valid.item()):
                raise ValueError("Invalid KV values")

        k, ks = self._encode_component(
            k, self.key_bits, self.key_group_size
        )

        v, vs = self._encode_component(
            v, self.value_bits, self.value_group_size
        )

        for i in range(first, last):
            self.table[b, i] = self.free.pop()

        for i in range(start // p, last):
            phys = int(self.table[b, i])
            left = max(start, i * p)
            right = min(end, (i + 1) * p)

            sl = slice(left - start, right - start)

            offset = mx.array(
                (phys, left - i * p, 0, 0),
                dtype=mx.int32
            )

            for name, data in (
                ("keys", k),
                ("values", v),
                ("key_scales", ks),
                ("value_scales", vs)
            ):
                if data is not None:
                    setattr(
                        self,
                        name,
                        mx.slice_update(
                            getattr(self, name),
                            data[sl][None],
                            offset,
                            axes=(0, 1, 2, 3)
                        )
                    )

        self.lengths[b] = end

        if self.eager_updates:
            mx.eval(
                self.keys,
                self.values,
                self.key_scales,
                self.value_scales
            )

    def to_device(self):
        import numpy as np

        linear = bool(np.all(
            (self.table < 0)
            | (
                self.table
                == np.arange(self.table.size).reshape(
                    self.table.shape
                )
            )
        ))

        return AsymmetricDeviceCache(
            self.keys,
            self.values,
            self.key_scales,
            self.value_scales,
            mx.array(self.table),
            mx.array(self.lengths),
            self.head_dim,
            self.key_bits,
            self.value_bits,
            self.key_group_size,
            self.value_group_size,
            int(self.lengths.max()),
            linear
        )

    @property
    def nbytes(self):
        return sum(
            x.nbytes for x in (
                self.keys,
                self.values,
                self.key_scales,
                self.value_scales,
                self.table,
                self.lengths
            )
        )
