"""Forward dense GQA. Shapes are [batch, heads, sequence, features]."""

from functools import lru_cache
from pathlib import Path

import mlx.core as mx

_SOURCES = Path(__file__).with_name("msl")
_INPUTS = {
    "scores": ["q", "k", "lens"],
    "values": ["scores", "v", "lens"],
    "online": ["q", "k", "v", "lens"],
    "simd": ["q", "k", "v", "lens"],
    "prefill": ["q", "k", "v", "lens"],
    "merge": ["parts"],
}


@lru_cache(maxsize=None)
def _kernel(stage, width=1):
    source = (_SOURCES / f"dense_{stage}.metal").read_text()
    header = (_SOURCES / "dense_common.h").read_text()
    if stage == "simd":
        if width == 1:
            load = "dst[j][0] = float(ptr[(base) + (j)*32 + lane]);"
        else:
            load = (
                f"auto vec = reinterpret_cast<const device metal::packed_vec<T,{width}>*>"
                "(ptr + (base))[(j)*32 + lane]; "
                f"for (int u=0; u<{width}; ++u) dst[j][u] = float(vec[u]);"
            )
        header += "\n#define LOAD_VECTOR(dst, ptr, base, j) { " + load + " }\n"
    return mx.fast.metal_kernel(
        name=f"mtk_dense_{stage}_w{width}", input_names=_INPUTS[stage],
        output_names=["out"], source=source, header=header,
    )


def _run(stage, inputs, shape, dtype, threads, group, template, width=1):
    return _kernel(stage, width)(
        inputs=inputs, template=list(template.items()), grid=(threads, 1, 1),
        threadgroup=(min(threads, group), 1, 1), output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]


def dense(q, k, v, lengths=None, causal=True, variant="simd", splits=1,
          tile=4, simdgroups=1, width=1):
    """Bottom-right causal alignment. Fully masked rows return zero.

    Lengths are device-resident int32, clipped to [0, capacity] in MSL.
    simd distributes the features of one row among 32 lanes, optionally
    assigning disjoint KV partitions to additional SIMDgroups. prefill
    reuses each K/V load across two adjacent query rows.
    """
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("expected BHQD queries and matching BHKD keys and values")
    b, h, nq, d = q.shape
    bk, hk, n, dk = k.shape
    if min(b, h, nq, hk, n) <= 0 or b != bk or d != dk or h % hk:
        raise ValueError("incompatible grouped attention dimensions")
    if d not in (64, 128, 256):
        raise ValueError("head dimension must be 64, 128 or 256")
    if q.dtype not in (mx.float16, mx.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k and v must have the same FP16/FP32 dtype")
    if splits not in (1, 2, 4, 8, 16) or (splits != 1 and variant != "simd"):
        raise ValueError("unsupported partition count for variant")
    if tile not in (1, 2, 4, 8) or simdgroups not in (1, 2, 4, 8):
        raise ValueError("invalid SIMD tile or group size")
    if width not in (1, 2, 4) or d % (32 * width):
        raise ValueError("vector width must divide the per-lane feature count")
    rows = b * h * nq
    if max(k.size, q.size, rows * splits * (d + 2),
           rows * n if variant == "materialized" else 0) >= 2**31:
        raise ValueError("kernel indexing exceeds supported range")
    # A scalar broadcast is unnecessary when all batches have equal length.
    if lengths is None:
        lengths = mx.full((b,), n, dtype=mx.int32)
    if lengths.shape != (b,) or lengths.dtype != mx.int32:
        raise ValueError("lengths must be a [batch] int32 array")
    constants = dict(D=d, N=n, Q=nq, H=h, RATIO=h // hk, CAUSAL=causal)
    inputs = [q, k, v, lengths]
    if variant == "materialized":
        scores = _run("scores", [q, k, lengths], (b, h, nq, n), mx.float32,
                      rows * n, 128, constants)
        return _run("values", [scores, v, lengths], q.shape, q.dtype,
                    rows * d, 128, constants)
    if variant in ("online", "tiled"):
        features = 4 if variant == "tiled" else 1
        return _run("online", inputs, q.shape, q.dtype, rows*d//features, 128,
                    dict(constants, OUT_TILE=features))
    if variant == "prefill":
        jobs = b * h * ((nq + 1) // 2)
        return _run("prefill", inputs, q.shape, q.dtype, jobs*32,
                    simdgroups*32, constants)
    if variant != "simd":
        raise ValueError(f"unknown dense variant {variant!r}")
    part_shape = q.shape if splits == 1 else (rows, splits, d + 2)
    parts = _run("simd", inputs, part_shape, q.dtype if splits == 1 else mx.float32,
                 rows*splits*32, simdgroups*32,
                 dict(constants, S=splits, TILE=tile, W=width, T=q.dtype), width)
    if splits == 1:
        return parts
    return _run("merge", [parts], q.shape, q.dtype, rows*d, 128, dict(D=d, S=splits))
