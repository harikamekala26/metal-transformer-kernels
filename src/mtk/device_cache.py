"""GPU-backed paged KV cache with host-only page ownership metadata."""
import numpy as np
import mlx.core as mx
from .cache import DeviceCache
from .fused_quant import encode as metal_encode

class ResidentPagedCache:
    def __init__(self, batch_size, kv_heads, head_dim, max_length, page_size=16, bits=16, group_size=32, capacity_pages=None):
        if min(batch_size,kv_heads,head_dim,max_length,page_size,group_size)<=0 or bits not in (4,8,16) or (bits!=16 and head_dim%group_size) or (bits==4 and head_dim%2):
            raise ValueError('invalid cache configuration')
        blocks=(max_length+page_size-1)//page_size
        pages=batch_size*blocks if capacity_pages is None else capacity_pages
        if pages<=0 or max(max_length,pages,batch_size*blocks)>=2**31 or pages*page_size>=2**32:
            raise ValueError('invalid page capacity')
        self.use_fused_quant = True
        self.validate_values = True
        self.eager_updates = True
        self.reuse_update_offset = False
        self.bits,self.head_dim,self.kv_heads=bits,head_dim,kv_heads
        self.group_size,self.page_size,self.max_length=group_size,page_size,max_length
        self.table=np.full((batch_size,blocks),-1,np.int32)
        self.lengths=np.zeros(batch_size,np.int32)
        self.free=list(range(pages-1,-1,-1))
        shape=(pages,page_size,kv_heads,head_dim//2 if bits==4 else head_dim)
        dtype={4:mx.uint8,8:mx.int8,16:mx.float16}[bits]
        self.keys=mx.zeros(shape,dtype=dtype); self.values=mx.zeros(shape,dtype=dtype)
        shape=(pages,page_size,kv_heads,head_dim//group_size) if bits!=16 else (0,)
        self.key_scales=mx.zeros(shape,dtype=mx.float16); self.value_scales=mx.zeros(shape,dtype=mx.float16)
        mx.eval(self.keys,self.values,self.key_scales,self.value_scales)

    def _encode(self,x):
        x=x.astype(mx.float32)
        if self.bits==16: return x.astype(mx.float16),None
        limit=(1<<(self.bits-1))-1
        g=x.reshape(*x.shape[:-1],-1,self.group_size)
        upper=np.float16(65504/limit)
        if float(upper)*limit>65504: upper=np.nextafter(upper,np.float16(0))
        s=mx.minimum(mx.maximum(mx.max(mx.abs(g),axis=-1)/limit,2**-24).astype(mx.float16),float(upper)).astype(mx.float16)
        q=mx.clip(mx.round(g/s[...,None].astype(mx.float32)),-limit,limit).astype(mx.int8).reshape(x.shape)
        if self.bits==4:
            u=q.astype(mx.uint8)&15
            q=u[...,::2]|(u[...,1::2]<<4)
        return q,s

    def append(self,b,k,v):
        if not 0<=b<len(self.lengths): raise IndexError('batch index')
        if k.ndim!=3 or k.shape!=v.shape or k.shape[1:]!=(self.kv_heads,self.head_dim): raise ValueError('invalid KV shape')
        start=int(self.lengths[b]); end=start+k.shape[0]; p=self.page_size
        first=(start+p-1)//p; last=(end+p-1)//p
        if end>self.max_length or last-first>len(self.free): raise BufferError('cache capacity exceeded')
        if end==start: return
        # Combine validation into a single GPU synchronization.
        if self.validate_values:
            valid_k = mx.all(mx.isfinite(k) & (mx.abs(k) <= 65504))
            valid_v = mx.all(mx.isfinite(v) & (mx.abs(v) <= 65504))
            if not bool((valid_k & valid_v).item()):
                raise ValueError('invalid KV values')
        if self.bits in (4, 8) and (self.bits == 8 or self.group_size % 2 == 0) and self.use_fused_quant:
            k,ks=metal_encode(k,self.bits,self.group_size)
            v,vs=metal_encode(v,self.bits,self.group_size)
        else:
            k,ks=self._encode(k); v,vs=self._encode(v)
        for i in range(first,last): self.table[b,i]=self.free.pop()
        for i in range(start//p,last):
            phys=int(self.table[b,i]); left=max(start,i*p); right=min(end,(i+1)*p)
            sl=slice(left-start,right-start); offset=(phys,left-i*p,0,0)
            shared_offset = (
                mx.array(offset, dtype=mx.int32)
                if self.reuse_update_offset else None
            )

            self.keys=mx.slice_update(self.keys,k[sl][None],(shared_offset if shared_offset is not None else mx.array(offset,dtype=mx.int32)),axes=(0,1,2,3))
            self.values=mx.slice_update(self.values,v[sl][None],(shared_offset if shared_offset is not None else mx.array(offset,dtype=mx.int32)),axes=(0,1,2,3))
            if ks is not None:
                self.key_scales=mx.slice_update(self.key_scales,ks[sl][None],(shared_offset if shared_offset is not None else mx.array(offset,dtype=mx.int32)),axes=(0,1,2,3))
                self.value_scales=mx.slice_update(self.value_scales,vs[sl][None],(shared_offset if shared_offset is not None else mx.array(offset,dtype=mx.int32)),axes=(0,1,2,3))
        self.lengths[b]=end
        if self.eager_updates:
            mx.eval(self.keys,self.values,self.key_scales,self.value_scales)

    def release(self,b):
        if not 0<=b<len(self.lengths): raise IndexError('batch index')
        self.free.extend(int(i) for i in self.table[b] if i>=0)
        self.table[b].fill(-1); self.lengths[b]=0

    def to_device(self):
        linear=bool(np.all((self.table<0)|(self.table==np.arange(self.table.size).reshape(self.table.shape))))
        return DeviceCache(self.keys,self.values,self.key_scales,self.value_scales,mx.array(self.table),mx.array(self.lengths),self.head_dim,self.group_size,self.bits,int(self.lengths.max()),linear)
