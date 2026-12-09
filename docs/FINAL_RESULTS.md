# Final Pretrained Evaluation

## Environment

- Apple M4 MacBook Air
- 10-core GPU, 16 GB unified memory
- MLX 0.32.5
- Custom Metal Shading Language kernels
- Qwen2.5-1.5B-Instruct, FP16 weights
- WikiText-2 raw test corpus

## Final configuration

- INT8 keys and packed INT4 values
- Independent symmetric group-wise quantization
- Group size 16 for keys and values
- FP16 quantization scales
- GPU-resident paged KV cache
- Fused on-the-fly dequantization
- Cooperative grouped-query attention
- Online softmax and Split-K reduction
- Profile-guided token tiling

## Evaluation methodology

- Context lengths: 4096, 8192, 16384
- Three corpus windows per context
- 128 teacher-forced scored tokens per run
- Six inference backends
- Randomized backend execution order
- 54 evaluation runs
- 6912 scored tokens across all backends
- 6858 timed decode steps
- 1152 scored tokens per backend

## Quality

| Backend | PPL | Change | Top-1 agreement |
|---|---:|---:|---:|
| Native FP16 | 12.6343 | 0.00% | 100.00% |
| Native INT8 | 12.6765 | +0.33% | 98.35% |
| Metal FP16 | 12.6315 | -0.02% | 99.74% |
| Metal INT8 | 12.6501 | +0.13% | 98.61% |
| Mixed-24 | 12.9321 | +2.36% | 90.28% |
| Asymmetric K8/V4 | 12.6527 | +0.15% | 96.96% |

## Physical KV allocation

| Context | Native FP16 MiB | Asymmetric MiB | Reduction |
|---|---:|---:|---:|
| 4096 | 119.00 | 50.54 | 57.53% |
| 8192 | 231.00 | 99.55 | 56.91% |
| 16384 | 455.00 | 197.56 | 56.58% |

The theoretical payload and scale reduction is 56.25%.
Measured allocation reductions also reflect differences
in page allocation and native cache capacity rounding.

## Decode throughput

| Context | Native FP16 | Metal FP16 | Asymmetric |
|---|---:|---:|---:|
| 4096 | 24.49 | 20.68 | 22.84 |
| 8192 | 25.95 | 22.29 | 22.88 |
| 16384 | 24.13 | 19.79 | 19.91 |

Throughput is reported in tokens per second.

## Asymmetric kernel optimization

At 16384 context:

- Untiled median latency: 0.8685 ms
- Tiled median latency: 0.5670 ms
- Kernel speedup: 1.532x
- Median latency reduction: 34.72%
- P95 latency reduction: 35.99%

These are isolated kernel measurements.

## Correctness

604 regression tests passed.

## Limitations

- Evaluated on a single Apple M4 system.
- Quality evaluation covers sampled corpus windows,
  not the complete WikiText-2 test corpus.
- Teacher-forced agreement is not a downstream task
  accuracy or free-running generation quality metric.
- Native FP16 remains faster end-to-end.
- Kernel tuning and selection use the same timing samples.
- Trusted fast decode assumes finite valid model outputs.
- The custom pretrained adapter supports batch size one
  and does not support chunked prefill.
- Results should not be generalized to other models
  or hardware without additional validation.
