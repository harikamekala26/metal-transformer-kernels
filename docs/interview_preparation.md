# Interview preparation

## What makes single-token attention expensive?

At decode time the query has one row per head. Computing QKᵀ and multiplying probabilities by V costs approximately $4BH_qND$ FLOPs for one layer, counting a multiply-add as two. Reading K and V once in FP16 costs $4BH_{kv}ND$ bytes. The ideal intensity approaches $H_q/H_{kv}$ FLOP/byte when KV dominates traffic. A 32:8 GQA layer has an ideal intensity near 4. Separate query heads can still reload shared keys and values. Memory system reuse determines whether those loads reach DRAM.

**Why does GQA shrink the cache?** Eight distinct KV heads carry a quarter of the state of 32 distinct heads at the same dimension. Indexing by integer head group lets attention consume this representation directly. In the 4,096-token GQA experiment, materializing head repeats before grouped MLX attention increased median latency in the recorded sweep. MLX grouped and expanded also differ in intermediate shapes and MLX scheduling. [Sweep data](../results/sweep.json)

## How can softmax stream when its denominator depends on future keys?

Maintain the maximum logit, sum of exponentials relative to that maximum, and unnormalized weighted V sum. When a larger logit arrives, multiply both accumulated sums by the exponential of the difference between old and new maxima. Divide the vector sum by the scalar sum after the final tile. This removes the full score matrix from the memory footprint. The four-feature register tile shares one scalar dot product across four output accumulators. The 32-lane kernel goes further by partitioning features and combining partial dots with a SIMD reduction. [Derivation and kernel mappings](architecture.md)

**Why can a scalar online kernel lose to a materializing kernel?** Our scalar implementation recomputes a full dot product for every output feature. Saving intermediate writes can cost more arithmetic than the writes saved. On the short MHA decode the scalar online stage took longer than the materialized baseline. Increasing the per-thread output tile reduced that gap. More registers per thread can constrain concurrency; the timing alone cannot identify spills. [Ablation samples](../results/sweep.json)

**How does prefill change the design?** Adjacent queries share many visible keys and values. The two-row prefill kernel loads K/V once per token into lane-local registers and updates two query states. It tracks separate visibility limits and predicates the second row for odd Q. Single-token decode exposes no adjacent query for this reuse. [Prefill kernel](../src/mtk/msl/dense_prefill.metal)

## Why split the keys if the query already fits in one SIMDgroup?

A single batch and 32 query heads have only 32 row jobs at decode. Sixteen partitions create 512 jobs; each scans a shorter interval. Each partial carries its own maximum and mass. The reduction rescales each numerator and denominator into the common maximum's coordinate system before summing. A mean of normalized partial outputs would give short partitions and low-scoring partitions too much weight.

**Where does Split-K stop helping?** Each split adds a vector plus two statistics per row in FP32. A second dispatch reads partials; intervals shrink and can even become empty. For small contexts, this overhead can dominate. Keep head count, batch, dtype and resident buffers fixed when changing splits. The 4,096-token interleaved run retained different timings for fixed, tuned and MLX SDPA paths. The custom speedup against its own fixed configuration does not carry over to every baseline. [Interleaved timings](../results/paired.json)

## How do pages and quantization affect memory?

Logical token indices map through a per-sequence int32 page table. Freed physical IDs can be reused by other sequences. This permits independent growth with bounded tail waste per live sequence. The address computation adds a dependent load. The linear addressing ablation uses the same resident FP16 slab, row mapping, partitioning and reduction while bypassing the lookup for a verified identity table. It isolates the lookup on contiguous physical pages. A fragmented working set may have a different cache-hit profile. [Paired methods](../benchmarks/paired.py)

**Why does INT4 deliver less than 4× capacity savings?** The 4× ratio counts packed component bits. Each group also has a two-byte scale. Further costs include page tail slots, reserve capacity, page tables and valid lengths. Large empty reservations can dominate a small live sequence. For a G=32 full allocation, each component takes 0.5625 bytes before metadata. [Byte accounting](../src/mtk/cache.py)

**What work does fusion remove?** A separate dequantization materializes an FP16 copy for a later pass. Fusion sign-extends packed codes and applies scales in the same kernel that computes QK dots and the value-weighted sum. Results depend on group size, vector width, integer instructions, scale reads and memory reuse across heads. In the 4,096-token paged measurements, unpacking into separate buffers cost latency, yet the smaller compressed payload alone did not guarantee the fastest paged kernel. [Paged experiments](../results/paged.json)

**Which quantization failures deserve a regression test?** A zero vector needs a usable scale. Negative INT4 values require two's-complement sign extension. A less obvious case is a group containing 65504, the largest finite FP16 value. Rounding its positive scale upward can reconstruct a value that overflows FP16 after multiplication. Clamp the maximum scale toward zero until the reconstructed limit fits FP16. The regression uses positive and negative extrema and checks both separate unpack and fused GPU output. [Extrema tests](../tests/test_cache_gpu.py)

## How can a roofline guide configuration search?

Estimate $I=F/B$ from useful attention FLOPs and ideal tensor traffic. With measured sustainable bandwidth $W$ and a compute proxy $P$, the model gives $\min(P,IW)$. The M4 add and FP16 GEMM measurements produce a ridge near 32 FLOP/byte. At an ideal intensity near four, there is a reason to test more independent memory work via Split-K. The FP16 GEMM ceiling uses a different instruction mix from FP32 reductions and exponentials. Effective bandwidth uses modeled bytes divided by elapsed time. It cannot count DRAM transactions, measure SIMD occupancy or establish a specific stall cause. [Measurement data](../results/roofline.json)

**What should an autotuner reject?** Unsupported D, incompatible vector widths, excessive threadgroup size and invalid split counts can be filtered before timing. Reject candidates whose output fails a reference comparison, and cache the fastest eligible configuration for its hardware, software and workload key. Repeat the winner against the fixed kernel with fresh samples to check selection noise. Time an optimized library baseline on identical inputs. [Tuner](../src/mtk/tuning.py) · [Calibration results](../results/tune.json)

## How do you separate numerical error, API overhead and model quality?

- Compare dense MSL with an FP64 NumPy oracle and optimized MLX on seeded inputs. Include non-aligned intervals, right-aligned causal blocks, ragged prefixes and several group ratios. Large softmax inputs exercise max rescaling. Maximum absolute error catches a single outlier; relative L2 and cosine quantify different aggregate effects.
- Compare paged attention against a dense reference reconstructed from the *same stored codes and scales*. Compare again against the original FP16 KV to expose quantization loss. A close match to the first reference can coexist with an appreciable change against the second.
- Force lazy MLX arrays to evaluate and synchronize before stopping the timer. Record the first call, warm-ups, and steady-state samples separately. First-call time includes initialization and compilation when a cache misses. Warm resident-cache measurements omit append and upload costs. Short synchronized calls also include Python and scheduling overhead.
- Interleave close competitors. A series of medians measured sequentially can track thermal state or concurrent work. Thermal warning snapshots provide limited context. Small sample sizes make high-percentile estimates especially noisy. Compare model token rates only after including projections, cache update, sampling and sequential dependencies.
- Check incremental logits against a causal full-prefix reference for the same weights and token sequence. Greedy tokens can diverge after a small near-tied logit change. A seeded toy decoder supports a reproducible integration test; estimating language-model quality requires trained weights and representative data.

## What would you change next?

A device-resident append path could remove repeated host staging and snapshot uploads. Sharing a K/V tile across query heads might reduce repeated traffic when Hq/Hkv is large, at the expense of more live accumulator vectors. Establish a controlled comparison for each change and include cache updates when timing a full generation loop.
