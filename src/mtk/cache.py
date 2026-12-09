"""Fixed-capacity paged KV slabs. The host manager has a single writer."""
from dataclasses import dataclass
import operator

import numpy as np


def pack_int4(values):
    """Store two signed two's-complement values per byte, low nibble first."""
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or values.shape[-1] % 2 or np.any((values < -8) | (values > 7)):
        raise ValueError("INT4 pairs require integers in [-8,7] and an even width")
    nibble = values.astype(np.uint8) & 15
    return nibble[..., ::2] | (nibble[..., 1::2] << 4)


def unpack_int4(packed):
    packed = np.asarray(packed, dtype=np.uint8)
    pairs = np.stack((packed & 15, packed >> 4), axis=-1)
    return ((pairs.astype(np.int8) ^ 8) - 8).reshape(*packed.shape[:-1], -1)


def _encode(x, bits, group_size):
    x = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x)) or np.any(np.abs(x) > 65504):
        raise ValueError("cache input must be representable within finite FP16 range")
    if bits == 16:
        return x.astype(np.float16), None
    limit = (1 << (bits - 1)) - 1
    grouped = x.reshape(*x.shape[:-1], -1, group_size)
    max_abs = np.max(np.abs(grouped), axis=-1)
    scales = np.maximum(max_abs / limit, np.float32(2 ** -24)).astype(np.float16)
    # Rounding the scale up at FP16 maximum can reconstruct 65520+
    # (and overflow a half output). Round this upper bound toward zero.
    upper = np.float16(65504.0 / limit)
    if float(upper) * limit > 65504.0:
        upper = np.nextafter(upper, np.float16(0))
    scales = np.minimum(scales, upper)
    signed = np.clip(np.rint(grouped / scales[..., None].astype(np.float32)), -limit, limit)
    signed = signed.astype(np.int8).reshape(x.shape)
    return (signed if bits == 8 else pack_int4(signed)), scales


@dataclass(frozen=True)
class DeviceCache:
    keys: object
    values: object
    key_scales: object
    value_scales: object
    table: object
    lengths: object
    head_dim: int
    group_size: int
    bits: int
    longest: int
    linear_pages: bool = False


class PagedCache:
    """Page IDs index [physical_page, token, kv_head, feature] slabs."""
    def __init__(self, batch_size, kv_heads, head_dim, max_length, page_size=16,
                 bits=16, group_size=32, capacity_pages=None):
        if min(batch_size, kv_heads, head_dim, max_length, page_size, group_size) <= 0:
            raise ValueError("dimensions must be positive")
        if bits not in (4, 8, 16) or (bits != 16 and head_dim % group_size) or (bits == 4 and head_dim % 2):
            raise ValueError("invalid precision or quantization group")
        self.bits, self.head_dim, self.kv_heads = bits, head_dim, kv_heads
        self.max_length, self.page_size, self.group_size = max_length, page_size, group_size
        logical_pages = (max_length + page_size - 1) // page_size
        pages = batch_size * logical_pages if capacity_pages is None else operator.index(capacity_pages)
        if pages <= 0:
            raise ValueError("capacity_pages must be positive")
        # lengths and page IDs are signed int32, token addresses are uint32.
        if max(max_length, pages, batch_size * logical_pages) >= 2**31 or pages * page_size >= 2**32:
            raise ValueError("cache exceeds Metal indexing limits")
        self.table = np.full((batch_size, logical_pages), -1, np.int32)
        self.lengths = np.zeros(batch_size, np.int32)
        self._free = np.arange(pages - 1, -1, -1, dtype=np.int32)
        self._available = pages
        slab = (pages, page_size, kv_heads)
        dtype = {4: np.uint8, 8: np.int8, 16: np.float16}[bits]
        self.keys = np.zeros((*slab, head_dim // 2 if bits == 4 else head_dim), dtype)
        self.values = np.zeros_like(self.keys)
        scales_shape = (*slab, head_dim // group_size) if bits != 16 else (0,)
        self.key_scales = np.zeros(scales_shape, np.float16)
        self.value_scales = np.zeros_like(self.key_scales)

    def _check_batch(self, b):
        if not 0 <= operator.index(b) < len(self.lengths):
            raise IndexError("batch index out of range")

    def append(self, batch_index, k, v):
        b = batch_index
        self._check_batch(b)
        k, v = np.asarray(k), np.asarray(v)
        if k.ndim != 3 or v.shape != k.shape or k.shape[1:] != (self.kv_heads, self.head_dim):
            raise ValueError("append expects matching [tokens,kv_heads,head_dim] arrays")
        start = int(self.lengths[b])
        end = start + len(k)
        p = self.page_size
        first_new, last = (start+p-1)//p, (end+p-1)//p
        if end > self.max_length or last-first_new > self._available:
            raise BufferError("cache capacity exceeded")
        if not len(k):
            return
        # Complete all input conversion before mutating page ownership.
        keys, ks = _encode(k, self.bits, self.group_size)
        values, vs = _encode(v, self.bits, self.group_size)
        for logical in range(first_new, last):
            self._available -= 1
            self.table[b, logical] = self._free[self._available]
        for pos in range(start//p, last):
            phys = self.table[b, pos]
            left, right = max(start, pos*p), min(end, (pos+1)*p)
            dst = (phys, slice(left-pos*p, right-pos*p))
            src = slice(left-start, right-start)
            self.keys[dst], self.values[dst] = keys[src], values[src]
            if ks is not None:
                self.key_scales[dst], self.value_scales[dst] = ks[src], vs[src]
        self.lengths[b] = end

    def release(self, batch_index):
        self._check_batch(batch_index)
        row = self.table[batch_index]
        ids = row[row >= 0]
        self._free[self._available:self._available+len(ids)] = ids
        self._available += len(ids)
        row.fill(-1)
        self.lengths[batch_index] = 0

    def dense(self):
        shape = (len(self.lengths), self.kv_heads, int(self.lengths.max()), self.head_dim)
        outputs = []
        for data, scales in ((self.keys, self.key_scales), (self.values, self.value_scales)):
            out = np.zeros(shape, dtype=np.float32)
            for b, length in enumerate(self.lengths):
                count = int(length)
                if not count:
                    continue
                ids = self.table[b, :(count+self.page_size-1)//self.page_size]
                gathered = data[ids].reshape(-1, *data.shape[2:])[:count]
                if self.bits != 16:
                    codes = gathered if self.bits == 8 else unpack_int4(gathered)
                    factors = scales[ids].reshape(-1, *scales.shape[2:])[:count]
                    grouped = codes.reshape(*factors.shape, self.group_size)
                    gathered = (grouped * factors[..., None].astype(np.float32)).reshape(count,self.kv_heads,self.head_dim)
                out[b, :, :count] = gathered.transpose(1,0,2)
            outputs.append(out)
        return tuple(outputs)

    def memory_report(self):
        """Exact array bytes. Excludes Python headers and driver allocator bookkeeping."""
        tokens = int(self.lengths.sum())
        logical = tokens * self.kv_heads * self.head_dim * 4
        payload = self.keys.nbytes + self.values.nbytes
        scales = self.key_scales.nbytes + self.value_scales.nbytes
        table = self.table.nbytes + self.lengths.nbytes
        resident = payload + scales + table
        allocated_tokens = (len(self._free)-self._available)*self.page_size
        slot_bytes = (payload+scales)//(len(self._free)*self.page_size)
        return dict(logical_fp16_bytes=logical, raw_compression=16/self.bits,
                    payload_bytes=payload, scale_bytes=scales, table_length_bytes=table,
                    tail_padding_bytes=(allocated_tokens-tokens)*slot_bytes,
                    free_capacity_bytes=self._available*self.page_size*slot_bytes,
                    host_freelist_bytes=self._free.nbytes, device_array_bytes=resident,
                    host_array_bytes=resident+self._free.nbytes,
                    actual_compression=logical/resident)

    def to_device(self):
        """Copy a snapshot. Mutations require another upload before device decoding."""
        import mlx.core as mx
        data = [mx.array(x) for x in (self.keys,self.values,self.key_scales,self.value_scales,
                                       self.table,self.lengths)]
        # The direct-address ablation is valid only when every live physical
        # page equals its row-major logical ID. Unused slots are never read.
        expected = np.arange(self.table.size, dtype=np.int32).reshape(self.table.shape)
        linear = bool(np.all((self.table < 0) | (self.table == expected)))
        return DeviceCache(*data, self.head_dim, self.group_size, self.bits,
                           int(self.lengths.max()), linear)
