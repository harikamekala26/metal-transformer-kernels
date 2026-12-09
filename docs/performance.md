# Attention performance on a 10-core Apple M4 GPU

At 4,096 cached tokens, the dense Split-K implementation took **0.494 ms** to decode one query across 32 heads. The same code with a single partition took **2.603 ms**. MLX SDPA took **0.444 ms**. These medians come from 61 interleaved rounds with equal inputs, FP16 storage, eight KV heads and 128 features per head. [Interleaved timings and order](../results/paired.json)

| Implementation | Median (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| MLX SDPA | 0.444 | 1.125 | 1.322 |
| Auto-selected custom dense | 0.494 | 1.254 | 1.403 |
| Fixed custom dense, one partition | 2.603 | 4.350 | 4.680 |
| Linear physical addressing, FP16 | 0.481 | 1.166 | 1.285 |
| Page-table lookup, FP16 | 0.500 | 1.214 | 1.292 |

The final two rows use the same page-major slabs, query, eight partitions and 32-token page size. The linear variant computes the physical page ID directly on an identity mapping. Median paired latency increased by 0.0185 ms when the kernel read the table. Fragmentation and workload changes could affect this cost. [Paired samples](../results/paired.json)

![Decode latency across representative shapes and 4096-token paged cache measurements](../results/latency.svg)

## Cache representation and fusion

| Format | Raw / actual compression | Median (ms) | Effective GB/s | Output relative L2 vs FP16 | Output cosine vs FP16 |
|---|---:|---:|---:|---:|---:|
| FP16 | 1 / 1.00× | 0.575 | 29.19 | 0.000322 | 1.00000 |
| INT8 | 2 / 1.88× | 0.919 | 9.72 | 0.007682 | 0.99997 |
| INT4 | 4 / 3.56× | 1.218 | 3.89 | 0.132915 | 0.99121 |

Each row uses a 4,096-token full cache, eight partitions, scalar loads, 32-token pages and groups of 32 features per FP16 scale. Actual compression divides the live FP16 payload by the allocated device-array bytes, including scales, page table, lengths, free slabs and padding. This experiment filled every page. The host manager also owns a copy and a free list. Python metadata and opaque driver allocations fall outside this byte ratio. Effective bandwidth uses ideal input and output bytes. Read amplification, intermediate traffic and cache hits require additional instrumentation. [Storage breakdown, kernel and quantization errors](../results/paged.json)

At the same settings, materializing both dequantized physical slabs before invoking the FP16 paged kernel took 2.257 ms for INT8 and 3.238 ms for INT4. The fused path saves intermediate writes and reads. It still performs unpacking, scaling and accumulation within each query head. Increasing load width from one to four reduced INT4 median from 1.218 to 0.737 ms in this sweep. FP16 at width four rose to 1.207 ms from 0.575 ms. Choosing width from compression alone would miss this reversal. Timing cannot distinguish register pressure, instruction mix and cache effects here. [Page-size, group-size, vector-width and fusion trials](../results/paged.json)

## Dense ablations

- **Online accumulation.** On the 63-query, 127-key prefill, materialized custom attention took 0.684 ms. The scalar streaming implementation took 0.978 ms. It eliminates the score buffer but recomputes the same query-key dot product per output feature. Reusing one dot for four adjacent features reduced the median to 0.915 ms. The tiled and scalar variants share the same update rule. [Prefill timings](../results/sweep.json)
- **Lane cooperation.** SIMD reductions split each dot across 32 lanes and share scores across the output vector. At the same prefill shape the SIMD path took 0.733 ms. Processing a pair of query rows per SIMDgroup took 0.502 ms. This comparison changes the scoring loop, register ownership and memory access pattern together. [Prefill variants](../results/sweep.json)
- **Native head mapping.** At the focused decode shape, MLX grouped matmul with native KV heads took 1.385 ms. Explicitly repeating each KV head four times inside the timed operation took 4.732 ms. Both used FP32 score accumulation. On the short prefill the expanded path took 0.529 ms and the grouped path took 0.770 ms. The matmul shapes also change and the benefit depends on workload. [Grouped and expanded trials](../results/sweep.json)
- **Split-K.** With tile size four, scalar width and one SIMDgroup per threadgroup, split factors 1, 2, 4, 8 and 16 took 2.567, 1.498, 0.969, 0.599 and 0.471 ms, respectively, in the configuration search. The increase from 32 to 512 independent SIMDgroup jobs outweighed the FP32 partial-buffer traffic and second dispatch at this shape. The interleaved run confirmed a 5.27× latency ratio for one versus sixteen partitions. [Search trials](../results/tune.json) · [Independent retest](../results/paired.json)

## Measured roofline and search

The 16,777,216-element FP32 add moved an estimated 83.22 GB/s, counting two reads and one write. Apple's M4 MacBook Air specification lists 120 GB/s memory bandwidth. The 2,048-square FP16 GEMM delivered 2.699 TFLOP/s at two FLOPs per multiply-add. These are synchronized wall-clock results. FP16 matrix multiplication and FP32 SIMD attention have different execution paths. The measured ridge of 32.43 FLOP/byte provides a search heuristic. [Calibration timings](../results/roofline.json) · [Apple specifications](https://support.apple.com/en-us/122209)

For B batches, H query heads, dimension D and A causally visible query-key pairs per head, attention work is estimated as 4 B H D A FLOPs for scoring and weighted values. Exponentials, reductions, masking, address arithmetic and dequantization are omitted. The dense byte model counts one read each for Q, K and V and one output write. At the focus shape the intensity is 4.00 FLOP/byte with full KV reuse and the bandwidth roof is approximately 333 GFLOP/s. The tuned retest achieved 34.10 ideal GB/s, or roughly 136 GFLOP/s. Drawing closer to the bandwidth roof requires sufficient independent work and KV reuse. This model cannot establish DRAM saturation. [Retest metrics](../results/tune.json)

![Measured roofline with attention estimates](../results/roofline.svg)

The tuner samples threadgroups of 32–256 threads, 1–8 scored tokens per tile, scalar/2/4-wide memory accesses and 1–16 KV partitions. Below the measured ridge it adds wide-load trials with more partitions. Above the ridge it spends that additional budget on larger register tiles at low split counts. Candidate order is shuffled with a fixed seed. Each measured candidate must satisfy dimension and launch bounds and pass comparison to MLX SDPA. The 31 focus trials are a bounded subset of the full product. Secondary shapes screen the five split counts. The saved database keys include GPU name/architecture, unified memory, OS and MLX versions, tensor shapes, dtype, raggedness and masking. Changing those fields triggers the default SIMD path. GPU core count should be checked against the hardware manifest when transferring a database across machines bearing the same chip name. [Candidate measurements](../results/tune.json) · [Secondary shapes](../results/dispatch.json) · [Dispatch database](../results/tuned.json)

![Search over split counts and threadgroup sizes](../results/search.svg)

## Reproduce the study

From the repository root after environment setup, run the following commands on an idle Apple Silicon machine.

```sh
.venv/bin/python benchmarks/run.py roofline
.venv/bin/python benchmarks/run.py sweep
.venv/bin/python benchmarks/run.py tune
.venv/bin/python benchmarks/run.py dispatch
.venv/bin/python benchmarks/run.py paged
.venv/bin/python benchmarks/paired.py
.venv/bin/python benchmarks/report.py
```

Use `--output DIRECTORY` for a new run and `--results DIRECTORY` for plotting. The shape sweep covers each requested axis through eight representative workloads, including MHA, GQA, MQA, an odd prefill length and a 16,384-token decode. Shapes vary across the context-length plot. Paged timing and the wider configuration search focus on 4,096 tokens. The Cartesian product would weight many similar workloads and increase thermal drift. [Workload definitions and benchmark code](../benchmarks/run.py)

Inputs use NumPy seed 27 and are materialized before timing. Each sample creates a fresh lazy operation, evaluates its output and synchronizes the GPU. Timings include Python dispatch, MLX graph construction, output allocation and GPU completion. Inputs stay resident across repetitions and model projections, cache construction and upload are excluded. CPU NumPy is timed on small inputs with the same wall clock. The first call, which can include JIT and allocator setup, is recorded separately from three warmups and 21 repetitions. Compiler and OS caches may be warm. Isolated compiler time was unavailable. The paired experiment permutes five methods per round, retaining run order and raw samples. The small p99 sample size warrants caution. [Measurement harness](../benchmarks/common.py) · [Interleaved harness](../benchmarks/paired.py)

MLX active bytes at entry and peak additional active allocation accompany each measurement. These cover MLX-tracked device memory. Process RSS and transient driver allocations have different scopes. Timing runs include OS thermal warning snapshots; temperatures, clocks, occupancy, cache-hit rates, register spills and DRAM counters were unavailable. Across runs, the 4,096-token MLX SDPA median varied from 0.444 ms in the interleaved run to 0.947 ms in the initial baseline. System activity and dynamic clocks can affect results. Use matched within-run comparisons for performance claims. [Initial baseline](../results/baseline.json) · [Hardware and software manifest](../results/hardware.json)

---

# Final engineering outcomes

| Experiment | Result | Baseline |
|---|---:|---|
| Dense attention autotuning | 5.27x | Fixed custom kernel |
| Fused quantization | 6.96x | MLX operation-based encoder |
| Incremental KV updates | 1.26x | Existing MLX encoder path |
| Stable symmetric tiling | 1.69x | Selected untiled kernel |
| Asymmetric tiling | 1.53x | Selected untiled kernel |
| Last-token projection | 15.70% lower latency | Full vocabulary projection |
| Last-token projection | 35.83% lower peak memory | Full vocabulary projection |
| Asymmetric KV allocation | 56.58% reduction | Native FP16 at 16K |
| Aggregate perplexity | +0.15% | Native FP16 |
| Top-1 agreement | 96.96% | Native FP16 |

These measurements use different workloads and baselines.
They must not be multiplied into a combined speedup.

## Experiments that were not adopted

- Concatenated K/V quantization dispatch.
- Scale-load hoisting.
- Dual-input fused KV encoding.
- Shared cache-update offset tensors.
- Unconstrained vector-width changes.
- Uniform INT4 compression for pretrained inference.

Some reduced operation counts without delivering
meaningful latency improvements. Others introduced
unacceptable numerical or model-quality differences.

Experimental branches preserve these investigations.

## Final interpretation

The asymmetric implementation reduces physical KV
allocation while retaining near-baseline perplexity.
It does not outperform native MLX FP16 end-to-end.

The main engineering contribution is the validated
memory-quality-performance trade-off, supported by
custom GPU kernels, physical compressed storage,
controlled experiments and pretrained evaluation.

See FINAL_RESULTS.md for the final evaluation tables.
