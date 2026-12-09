"""Experimental fused symmetric KV encoder; one SIMDgroup per quantization group."""
from functools import lru_cache
import numpy as np
import mlx.core as mx

@lru_cache(None)
def _kernel(bits):
    store = '''for (uint i=lane; i<G; i+=32) {
        int q=int(clamp(rint(float(x[base+i])/scale),-float(LIMIT),float(LIMIT)));
        payload[base+i]=char(q);
    }''' if bits==8 else '''for (uint i=lane; i<G/2; i+=32) {
        int a=int(clamp(rint(float(x[base+2*i])/scale),-float(LIMIT),float(LIMIT)));
        int b=int(clamp(rint(float(x[base+2*i+1])/scale),-float(LIMIT),float(LIMIT)));
        payload[base/2+i]=uchar((uint(a)&15u)|((uint(b)&15u)<<4));
    }'''
    source='''uint tid=thread_position_in_grid.x;
    uint lane=tid%32, group=tid/32, base=group*G;
    float peak=0.0f;
    for(uint i=lane;i<G;i+=32) peak=max(peak,abs(float(x[base+i])));
    peak=simd_max(peak);
    half hs=min(half(max(peak/float(LIMIT),0x1p-24f)),half(upper[0]));
    float scale=float(hs);
    if(lane==0) scales[group]=hs;
    '''+store
    return mx.fast.metal_kernel(name=f'kv_encode_{bits}',input_names=['x','upper'],output_names=['payload','scales'],source=source)

def encode(x,bits,group_size):
    if bits not in (4,8) or group_size<=0 or x.shape[-1]%group_size or (bits==4 and group_size%2):
        raise ValueError('unsupported quantization configuration')
    limit=(1<<(bits-1))-1
    upper=np.float16(65504/limit)
    if float(upper)*limit>65504: upper=np.nextafter(upper,np.float16(0))
    groups=x.size//group_size
    shape=(*x.shape[:-1],x.shape[-1]//group_size)
    payload_shape=(*x.shape[:-1],x.shape[-1]//(2 if bits==4 else 1))
    if not groups: return mx.zeros(payload_shape,dtype=mx.uint8 if bits==4 else mx.int8),mx.zeros(shape,dtype=mx.float16)
    return tuple(_kernel(bits)(inputs=[x,mx.array([float(upper)],dtype=mx.float16)],template=[('G',group_size),('LIMIT',limit)],grid=(groups*32,1,1),threadgroup=(32,1,1),output_shapes=[payload_shape,shape],output_dtypes=[mx.uint8 if bits==4 else mx.int8,mx.float16]))
