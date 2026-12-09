# Attention kernels and cache layout

The dense path consumes queries of shape `[B,Hq,Q,D]` and K/V of shape `[B,Hkv,N,D]`. The paged path consumes the same decode query (`Q=1`) plus a snapshot of physical pages. Both write one vector per query head. All attention kernels run through MLX runtime MSL compilation.

```mermaid
flowchart LR
    Q[Query tensor] --> Dense
    KV[Dense K and V] --> Dense[Dense SIMD kernel]
    CPU[Append K and V] --> Pages[Quantize and allocate pages]
    Pages --> Snapshot[Upload slabs, page table and lengths]
    Snapshot --> Fused[Paged dequantization and attention]
    Q --> Fused
    Dense --> Parts[Partial maximum, mass and vector]
    Fused --> Parts
    Parts --> Merge[Split-K merge]
    Merge --> O[Output tensor]
    Dense -->|one partition| O
    Fused -->|one partition| O
```

## Indexing and causal alignment

A query head indexes KV head `h // (Hq/Hkv)`. With 32 query heads and eight KV heads, heads 0–3 share KV head 0. Keys and values stay in their native layout. A dense causal query block is right-aligned within each sequence's valid prefix. Row `i` sees key indices below `length[b] - Q + i + 1`. Thus the final decode row can see the newly appended token. Each batch sequence may have a different valid length.

## Streaming reduction

For a score $s_t = q\cdot k_t/\sqrt D$, maintain the running maximum $m$, mass $z=\sum_t e^{s_t-m}$ and vector $u=\sum_t e^{s_t-m}v_t$. Initialize with $(-\infty,0,0)$. For a nonempty tile $T$ compute

$$
m' = \max(m, \max_{t\in T} s_t),\quad
z' = z e^{m-m'} + \sum_{t\in T} e^{s_t-m'},\quad
u' = u e^{m-m'} + \sum_{t\in T} e^{s_t-m'}v_t .
$$

Each exponential argument is nonpositive. FP32 accumulators retain precision across long sequences. The result is $u/z$ for nonempty rows. Independent splits can compute their own triples. Merge with $m_*=\max_p m_p$ and return

$$
o = \frac{\sum_{p:z_p>0} e^{m_p-m_*} u_p}{\sum_{p:z_p>0} e^{m_p-m_*} z_p}.
$$

Skipping zero-mass partitions avoids subtracting two negative infinities. The empty-row result is zero in the custom kernels. The shared reference functions require at least one visible key in every row.

## Dense kernel variants

| Variant | Work assigned to one execution unit | Additional storage |
| --- | --- | --- |
| Materialized | A thread computes one QK score. A second pass computes softmax-weighted values. | FP32 score tensor of size B × Hq × Q × N |
| Online | One thread streams keys for one output feature. It recomputes the dot product for other output features. | Running maximum, mass and one numerator |
| Tiled | Each thread shares a score across four output features. | Four numerators in registers |
| SIMD decode | A 32-lane group splits D features and uses `simd_sum` for the dot product. A bounded token tile uses SIMD maximum and sum to update softmax. | Query components, tile scores and partial output in registers |
| Two-row prefill | A SIMDgroup handles two adjacent queries of the same head, reusing K/V loads. Each row has independent visibility and softmax state. | Two local states |
| Split-K | Independent jobs stream disjoint key intervals. A second launch merges their states. | FP32 partials of size B × Hq × Q × splits × (D+2) |

SIMDgroups within a threadgroup work independently. Dense W-wide loads assign lane $l$ a contiguous run of $W$ components; the next stripe starts $32W$ features later. This requires $D$ divisible by $32W$. Scalar online, four-feature tiled, SIMD and two-row prefill kernels change different amounts of work. A cross-variant timing includes all differences between the kernels.

## Physical pages

For a physical page size P and token t, read `page = table[b,t//P]` and `offset = t%P`. The host owns separate contiguous K and V slabs with axes `[physical_page, offset, kv_head, feature_or_packed_byte]`. Table entries beyond the live prefix are −1. Allocation pops a page ID from a fixed-capacity free list. Release returns all IDs for a sequence. Appending to a partially filled page uses its existing tail before allocating another page. A sequence can therefore span unrelated physical addresses.

FP16 stores two bytes per component. INT8 stores one signed byte. INT4 stores the even feature in the low nibble and the odd feature in the high nibble. The unpacked signed code is `(nibble ^ 8) - 8`. Symmetric quantization uses the ranges [−7,7] and [−127,127]. For each consecutive group of G features within a K or V vector, store a separate FP16 scale. The scale is the maximum absolute input divided by the positive code limit, floored at the smallest positive FP16 subnormal. Cap the stored scale so the largest reconstructed code fits finite FP16. Round to the nearest code using the stored scale and clip. The kernel applies each component's scale in FP32 in the dot product or weighted value update. Its temporary values occupy registers.

For a full slab, the component cost including scales is $b/8+2/G$ bytes at quantized bit width $b$. At G=32 this gives 0.5625 B/component for INT4 and 1.0625 for INT8. The ideal ratios including scales are 3.556× and 1.882×. The payload-only ratios are 4× and 2×. `memory_report()` divides logical FP16 bytes for live tokens by allocated payload, scales, table and length bytes for actual device-array compression. Tail padding and free capacity are subsets of those allocations. Host arrays and the allocator free list are counted separately. Driver bookkeeping, transient outputs and Python object headers are excluded. Sparse use of a large reserved pool can yield a ratio below 1×.

The host page manager uses a single writer. A device snapshot owns its array values and remains valid after released pages are reused on the host. The demo's snapshot upload transfers the full reserved slabs; this cost belongs in end-to-end timing. Backend-only measurements reuse a resident snapshot. A production cache would append and quantize on device, coordinate writers and reclamation across streams, and retain resident slabs between tokens.

## Numerical evidence and measurement scope

CPU tests cover nibble order, signed endpoints, quantization error, capacity failure atomicity, partial pages and reclamation. GPU tests compare a fused decode of fragmented pages with an independent dense reduction of the stored quantized values. The benchmark also compares with attention over the original FP16 cache. These comparisons respectively measure execution error and the combined effect of quantization and execution. See [GPU regression tests](../tests/test_cache_gpu.py) and [benchmark driver](../benchmarks/run.py).
