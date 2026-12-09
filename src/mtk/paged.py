"""Metal decode attention over immutable compressed page snapshots."""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

_MSL = Path(__file__).with_name("msl")


def _reader(bits, width, hoist_scales=False):
    """Generate aligned loads for K and V using identical indexing."""
    source = []
    for data, scale, comp in (("keys", "ks", "key"), ("values", "vs", "value")):
        base_type = {16: "half", 8: "char", 4: "uchar"}[bits]
        packed = bits == 4
        count = max(1, width // 2) if packed else width
        load_type = base_type + (str(count) if count > 1 else "")
        offset = "((vec*D+d)/2)" if packed else "(vec*D+d)"
        source.append(f"auto {comp}_load = *reinterpret_cast<device const {load_type}*>({data}+{offset});")
        source.append(f"float {comp}_components[WIDTH];")
        if hoist_scales and bits != 16:
            source.append(
                f"float {comp}_scale = "
                f"float({scale}[vec*(D/GROUP)+d/GROUP]);"
            )
        for j in range(width):
            index = j//2 if packed else j
            code = f"{comp}_load" + (f"[{index}]" if count > 1 else "")
            if packed:
                shift = "((d&1)*4)" if width == 1 else str((j%2)*4)
                code = f"(int(((uint({code}) >> {shift}) & 15u) ^ 8) - 8)"
            multiplier = "" if bits == 16 else f"*float({scale}[vec*(D/GROUP)+(d+{j})/GROUP])"
            if hoist_scales and bits != 16:
                multiplier = f"*{comp}_scale"
            source.append(f"{comp}_components[{j}] = float({code}){multiplier};")
    return "\n".join(source)


@lru_cache(None)
def _kernel(bits, width, split, cooperative=False,
            tile=1, hoist_scales=False):
    filename = ("paged_attention_cooperative.metal"
                if cooperative else "paged_attention.metal")
    if cooperative and tile > 1:
        filename = "paged_attention_tiled.metal"

    source = (_MSL / filename).read_text()
    stats = "if (!lane) { stats[row*2]=maximum; stats[row*2+1]=mass; }"
    source = source.replace("WRITE_STATS", stats if split else "").replace("READ_VECTOR", _reader(bits,width,hoist_scales))
    names = ["q","keys","values","table","lengths"] + (["ks","vs"] if bits != 16 else [])
    return mx.fast.metal_kernel(name=f"paged_{bits}_{width}_{int(split)}_{int(cooperative)}_{tile}_{int(hoist_scales)}", input_names=names,
                                output_names=["out","stats"] if split else ["out"], source=source)


@lru_cache(None)
def _merge():
    return mx.fast.metal_kernel(name="paged_merge", input_names=["partial","stats"],
                                output_names=["out"], source=(_MSL/"paged_merge.metal").read_text())


def paged_attention(q, cache, splits=8, vector_width=1,
                    linear_pages=False, cooperative=False,
                    tile=1, hoist_scales=False):
    """Decode [B,Hq,1,D]. Empty sequences return zeros."""
    b, h, n, d = q.shape
    _, page, hk, _ = cache.keys.shape
    if (b != cache.table.shape[0] or h <= 0 or h%hk or n != 1 or d != cache.head_dim
        or d not in (64,128,256) or q.dtype not in (mx.float16,mx.float32)):
        raise ValueError("incompatible decode query shape or dtype")
    if splits not in (1,2,4,8,16) or vector_width not in (1,2,4) or d % (32*vector_width):
        raise ValueError("unsupported Split-K or vector width for head dimension")
    if b*h*splits*max(d,2) >= 2**32:
        raise ValueError("partial outputs exceed Metal indexing limits")
    if linear_pages and not cache.linear_pages:
        raise ValueError("direct page addressing requires an identity page table")
    if hoist_scales and cache.bits != 16:
        if cache.group_size % vector_width:
            raise ValueError(
                "Scale hoisting requires aligned quantization groups"
            )

    inputs = [q,cache.keys,cache.values,cache.table,cache.lengths]
    if cache.bits != 16:
        inputs.extend([cache.key_scales,cache.value_scales])
    params = dict(D=d, HQ=h, HK=hk, SPLITS=splits, WIDTH=vector_width,
                  BLOCKS=cache.table.shape[1], PAGE=page, GROUP=cache.group_size, LINEAR=bool(linear_pages))
    if tile not in (1, 2, 4, 8):
        raise ValueError("unsupported attention tile size")

    if tile > 1 and not cooperative:
        raise ValueError("tiling requires cooperative GQA")

    if tile > 1:
        params["TILE"] = tile

    ratio = h // hk
    if cooperative and ratio not in (2, 4, 6, 8):
        raise ValueError("unsupported cooperative GQA ratio")

    threads = 32 * ratio if cooperative else 32
    groups = b * hk * splits if cooperative else b * h * splits
    rows = b*h*splits
    split = splits != 1
    outputs = _kernel(cache.bits,vector_width,split,cooperative,tile,hoist_scales)(
        inputs=inputs, template=list(params.items()), grid=(groups*threads,1,1), threadgroup=(threads,1,1),
        output_shapes=[(rows,d),(rows,2)] if split else [q.shape],
        output_dtypes=[mx.float32,mx.float32] if split else [q.dtype])
    if not split:
        return outputs[0]
    return _merge()(inputs=outputs, template=[("D",d),("SPLITS",splits)], grid=(b*h*32,1,1),
                    threadgroup=(32,1,1), output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def unpack_device(cache):
    """Materializing MLX ablation. Returns K,V in FP16, zero beyond each length."""
    n = cache.longest
    t = mx.arange(n)
    page = cache.keys.shape[1]
    phys = mx.maximum(cache.table[:, t // page], 0)
    def gather(data, scales):
        x = data[phys, t % page]
        if cache.bits == 4:
            x = mx.stack([x & 15, x >> 4], axis=-1).reshape(*x.shape[:-1], cache.head_dim)
            x = (x ^ 8).astype(mx.int8)-8
        if cache.bits != 16:
            s = scales[phys,t % page]
            x = (x.reshape(*s.shape,cache.group_size).astype(mx.float32)
                 * s[...,None]).reshape(*x.shape).astype(mx.float16)
        return mx.where((t[None,:] < cache.lengths[:,None])[:,:,None,None],x,0).transpose(0,2,1,3)
    return gather(cache.keys,cache.key_scales), gather(cache.values,cache.value_scales)
