"""Dual-input fused KV quantization without concatenation."""

from functools import lru_cache

import numpy as np
import mlx.core as mx


@lru_cache(None)
def _kernel(bits):

    store = """
    for (uint i=lane; i<G; i+=32) {
        int q=int(clamp(
            rint(float(x[base+i])/scale),
            -float(LIMIT), float(LIMIT)
        ));
        payload[base+i]=char(q);
    }
    """ if bits == 8 else """
    for (uint i=lane; i<G/2; i+=32) {
        int a=int(clamp(
            rint(float(x[base+2*i])/scale),
            -float(LIMIT), float(LIMIT)
        ));
        int b=int(clamp(
            rint(float(x[base+2*i+1])/scale),
            -float(LIMIT), float(LIMIT)
        ));
        payload[base/2+i]=uchar(
            (uint(a)&15u)|((uint(b)&15u)<<4)
        );
    }
    """

    source = """
    uint tid=thread_position_in_grid.x;
    uint lane=tid%32;
    uint gid=tid/32;

    bool is_value=gid>=uint(groups[0]);

    uint group=gid%uint(groups[0]);
    uint base=group*G;

    auto x=is_value ? v : k;

    auto payload=is_value ? vp : kp;
    auto scales=is_value ? vs : ks;

    float peak=0.0f;

    for(uint i=lane;i<G;i+=32)
        peak=max(peak,abs(float(x[base+i])));

    peak=simd_max(peak);

    half hs=min(
        half(max(peak/float(LIMIT),0x1p-24f)),
        half(upper[0])
    );

    float scale=float(hs);

    if(lane==0)
        scales[group]=hs;
    """ + store

    return mx.fast.metal_kernel(
        name=f"dual_kv_encode_{bits}",
        input_names=[
            "k", "v", "upper", "groups"
        ],
        output_names=[
            "kp", "ks", "vp", "vs"
        ],
        source=source
    )


def encode_kv(k, v, bits, group_size):

    if k.shape != v.shape:
        raise ValueError("KV shapes must match")

    if k.dtype != v.dtype:
        raise ValueError("KV dtypes must match")

    if (
        bits not in (4, 8)
        or group_size <= 0
        or k.shape[-1] % group_size
        or (bits == 4 and group_size % 2)
    ):
        raise ValueError(
            "Unsupported quantization configuration"
        )

    limit = (1 << (bits - 1)) - 1

    upper = np.float16(65504 / limit)

    if float(upper) * limit > 65504:
        upper = np.nextafter(
            upper, np.float16(0)
        )

    groups = k.size // group_size

    scale_shape = (
        *k.shape[:-1],
        k.shape[-1] // group_size
    )

    payload_shape = (
        *k.shape[:-1],
        k.shape[-1] // (2 if bits == 4 else 1)
    )

    dtype = mx.uint8 if bits == 4 else mx.int8

    if not groups:
        return (
            mx.zeros(payload_shape, dtype=dtype),
            mx.zeros(scale_shape, dtype=mx.float16),
            mx.zeros(payload_shape, dtype=dtype),
            mx.zeros(scale_shape, dtype=mx.float16)
        )

    return tuple(
        _kernel(bits)(
            inputs=[
                k,
                v,
                mx.array(
                    [float(upper)],
                    dtype=mx.float16
                ),
                mx.array(
                    [groups],
                    dtype=mx.uint32
                )
            ],
            template=[
                ("G", group_size),
                ("LIMIT", limit)
            ],
            grid=(groups * 64, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                payload_shape,
                scale_shape,
                payload_shape,
                scale_shape
            ],
            output_dtypes=[
                dtype,
                mx.float16,
                dtype,
                mx.float16
            ]
        )
    )
