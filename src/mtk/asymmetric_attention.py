"""Fused paged attention with independent K/V precision."""

from functools import lru_cache

import mlx.core as mx

from .paged import _MSL, _merge


def _reader(key_bits, value_bits, width):
    source = []

    for data, scale, comp, bits, group in (
        ("keys", "ks", "key", key_bits, "KGROUP"),
        ("values", "vs", "value", value_bits, "VGROUP")
    ):
        base_type = {
            16: "half",
            8: "char",
            4: "uchar"
        }[bits]

        packed = bits == 4
        count = max(1, width // 2) if packed else width

        load_type = base_type + (
            str(count) if count > 1 else ""
        )

        offset = (
            "((vec*D+d)/2)"
            if packed else "(vec*D+d)"
        )

        source.append(
            f"auto {comp}_load = "
            f"*reinterpret_cast<device const {load_type}*>"
            f"({data}+{offset});"
        )

        source.append(
            f"float {comp}_components[WIDTH];"
        )

        for j in range(width):
            index = j // 2 if packed else j

            code = f"{comp}_load" + (
                f"[{index}]" if count > 1 else ""
            )

            if packed:
                shift = (
                    "((d&1)*4)"
                    if width == 1
                    else str((j % 2) * 4)
                )

                code = (
                    f"(int(((uint({code}) >> "
                    f"{shift}) & 15u) ^ 8) - 8)"
                )

            multiplier = (
                "" if bits == 16 else
                f"*float({scale}[vec*(D/{group})"
                f"+(d+{j})/{group}])"
            )

            source.append(
                f"{comp}_components[{j}] = "
                f"float({code}){multiplier};"
            )

    return "\n".join(source)


@lru_cache(None)
def _kernel(kbits, vbits, width, split, cooperative, tile):
    filename = "paged_attention.metal"

    if cooperative:
        filename = (
            "paged_attention_tiled.metal"
            if tile > 1
            else "paged_attention_cooperative.metal"
        )

    source = (_MSL / filename).read_text()

    stats = (
        "if (!lane) { stats[row*2]=maximum; "
        "stats[row*2+1]=mass; }"
    )

    source = source.replace(
        "WRITE_STATS", stats if split else ""
    ).replace(
        "READ_VECTOR",
        _reader(kbits, vbits, width)
    )

    names = [
        "q", "keys", "values", "table", "lengths"
    ]

    if kbits < 16:
        names.append("ks")

    if vbits < 16:
        names.append("vs")

    return mx.fast.metal_kernel(
        name=(
            f"asym_{kbits}_{vbits}_{width}_"
            f"{int(split)}_{int(cooperative)}_{tile}"
        ),
        input_names=names,
        output_names=["out", "stats"] if split else ["out"],
        source=source
    )


def asymmetric_attention(
    q,
    cache,
    splits=16,
    vector_width=2,
    cooperative=False,
    tile=1,
    linear_pages=False
):
    if q.ndim != 4:
        raise ValueError("Invalid query rank")

    b, h, n, d = q.shape
    _, page, hk, _ = cache.keys.shape

    if (
        b != cache.table.shape[0]
        or h <= 0
        or h % hk
        or n != 1
        or d != cache.head_dim
        or d not in (64, 128, 256)
        or q.dtype not in (mx.float16, mx.float32)
    ):
        raise ValueError("Incompatible query")

    if (
        splits not in (1, 2, 4, 8, 16)
        or vector_width not in (1, 2, 4)
        or d % (32 * vector_width)
    ):
        raise ValueError("Invalid Split-K or vector width")

    if b * h * splits * max(d, 2) >= 2**32:
        raise ValueError("Metal indexing overflow")

    if tile not in (1, 2, 4, 8):
        raise ValueError("Invalid tile")

    if tile > 1 and not cooperative:
        raise ValueError("Tiling requires cooperative GQA")

    if linear_pages and not cache.linear_pages:
        raise ValueError("Nonidentity page table")

    ratio = h // hk

    if cooperative and ratio not in (2, 4, 6, 8):
        raise ValueError("Unsupported GQA ratio")

    inputs = [
        q, cache.keys, cache.values,
        cache.table, cache.lengths
    ]

    if cache.key_bits < 16:
        inputs.append(cache.key_scales)

    if cache.value_bits < 16:
        inputs.append(cache.value_scales)

    params = dict(
        D=d,
        HQ=h,
        HK=hk,
        SPLITS=splits,
        WIDTH=vector_width,
        BLOCKS=cache.table.shape[1],
        PAGE=page,
        KGROUP=cache.key_group_size,
        VGROUP=cache.value_group_size,
        LINEAR=bool(linear_pages)
    )

    if tile > 1:
        params["TILE"] = tile

    threads = 32 * ratio if cooperative else 32
    groups = b * hk * splits if cooperative else b * h * splits

    rows = b * h * splits
    split = splits != 1

    outputs = _kernel(
        cache.key_bits,
        cache.value_bits,
        vector_width,
        split,
        cooperative,
        tile
    )(
        inputs=inputs,
        template=list(params.items()),
        grid=(groups * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=(
            [(rows, d), (rows, 2)]
            if split else [q.shape]
        ),
        output_dtypes=(
            [mx.float32, mx.float32]
            if split else [q.dtype]
        )
    )

    if not split:
        return outputs[0]

    return _merge()(
        inputs=outputs,
        template=[("D", d), ("SPLITS", splits)],
        grid=(b * h * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype]
    )[0]


def unpack_asymmetric(cache):
    """Materialized correctness oracle, not the serving path."""

    t = mx.arange(cache.longest)
    page = cache.keys.shape[1]
    phys = mx.maximum(cache.table[:, t // page], 0)

    def gather(data, scales, bits, group):
        x = data[phys, t % page]

        if bits == 4:
            x = mx.stack(
                [x & 15, x >> 4],
                axis=-1
            ).reshape(*x.shape[:-1], cache.head_dim)

            x = (x ^ 8).astype(mx.int8) - 8

        if bits < 16:
            s = scales[phys, t % page]

            x = (
                x.reshape(*s.shape, group).astype(mx.float32)
                * s[..., None].astype(mx.float32)
            ).reshape(*x.shape).astype(mx.float16)

        return mx.where(
            (t[None, :] < cache.lengths[:, None])[:, :, None, None],
            x,
            0
        ).transpose(0, 2, 1, 3)

    return (
        gather(
            cache.keys, cache.key_scales,
            cache.key_bits, cache.key_group_size
        ),
        gather(
            cache.values, cache.value_scales,
            cache.value_bits, cache.value_group_size
        )
    )
