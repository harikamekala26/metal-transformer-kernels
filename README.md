# Hardware-Aware Transformer Kernels

Custom Metal GPU kernels and memory-efficient LLM
inference on Apple Silicon.

This project explores transformer inference optimization
from GPU execution and memory layout through pretrained
model integration. It implements custom attention kernels,
GPU-resident paged KV caches, fused quantization,
asymmetric compression, and hardware-aware dispatch
using Metal Shading Language, MLX, and Python.

## Highlights

- 5.27x attention kernel speedup over a fixed custom baseline.
- 6.96x fused group-wise quantization encoder speedup.
- 1.69x numerically constrained tiled attention speedup.
- 56.58% lower allocated KV memory at 16K context
  on Qwen2.5-1.5B-Instruct.
- 0.15% aggregate perplexity degradation with
  asymmetric INT8-key/INT4-value compression.
- 96.96% teacher-forced top-1 prediction agreement.
- 604 passing regression tests.

Results use different experimental baselines and
must not be combined into a single speedup claim.

## Architecture

    Qwen2.5-1.5B / Synthetic Transformer
                    |
          Q/K/V Projections + RoPE
                    |
          GPU-Resident Paged Cache
             /                \
        INT8 Keys          INT4 Values
        FP16 Scales        FP16 Scales
             \                /
          Profile-Guided Dispatch
                    |
          Custom Metal Attention
          - Cooperative GQA
          - Vectorized compressed reads
          - Fused dequantization
          - Token tiling
          - Online softmax
          - Split-K reduction
                    |
             Attention Output

## Technical implementation

### Attention kernels

- Native MHA, GQA and MQA support in dense kernels.
- Shape-specialized Metal execution.
- SIMDgroup reductions and register tiling.
- Numerically stable online softmax.
- Split-K attention and stable partition merging.
- Cooperative sharing of KV data across query heads.
- Multi-token threadgroup tiling.
- No materialized full attention-score matrix in
  the optimized decode path.

### KV cache

- GPU-resident paged storage.
- Incremental cache updates and page reuse.
- FP16, INT8 and packed INT4 storage.
- Independent key/value precision and group sizes.
- Fused SIMDgroup quantization and nibble packing.
- On-the-fly dequantization inside attention.
- No full FP16 cache reconstruction during custom decode.

### Hardware-aware optimization

- Measured bandwidth and compute roofline.
- Split-K, vector-width and tile-size exploration.
- Context-dependent kernel dispatch.
- Numerical-equivalence checks for tiled configurations.
- Median and P95 latency acceptance criteria.
- Randomized interleaved benchmark measurements.

### Pretrained inference

- Qwen2.5-1.5B-Instruct integration through MLX-LM.
- Native and custom attention backends.
- Layer-wise quantization sensitivity analysis.
- Mixed-precision and asymmetric KV compression.
- Last-token vocabulary projection optimization.
- Teacher-forced perplexity and prediction agreement.
- Physical cache allocation and throughput measurements.

## Final pretrained results

Apple M4 MacBook Air, 10-core GPU, 16 GB unified memory.

### Quality

| Backend | Perplexity | PPL change | Top-1 agreement |
|---|---:|---:|---:|
| Native FP16 | 12.6343 | Baseline | 100% |
| Native INT8 | 12.6765 | +0.33% | 98.35% |
| Metal FP16 | 12.6315 | -0.02% | 99.74% |
| Metal INT8 | 12.6501 | +0.13% | 98.61% |
| Mixed-24 | 12.9321 | +2.36% | 90.28% |
| Asymmetric K8/V4 | 12.6527 | +0.15% | 96.96% |

### Allocated KV memory

| Context | Native FP16 | Asymmetric K8/V4 | Reduction |
|---|---:|---:|---:|
| 4K | 119.00 MiB | 50.54 MiB | 57.53% |
| 8K | 231.00 MiB | 99.55 MiB | 56.91% |
| 16K | 455.00 MiB | 197.56 MiB | 56.58% |

### Decode throughput

| Context | Native FP16 | Metal FP16 | Asymmetric |
|---|---:|---:|---:|
| 4K | 24.49 tok/s | 20.68 tok/s | 22.84 tok/s |
| 8K | 25.95 tok/s | 22.29 tok/s | 22.88 tok/s |
| 16K | 24.13 tok/s | 19.79 tok/s | 19.91 tok/s |

The asymmetric implementation prioritizes memory
efficiency while maintaining near-baseline perplexity.
Native MLX FP16 remains faster end-to-end.

### Asymmetric attention latency

| Context | Untiled | Optimized | Speedup |
|---|---:|---:|---:|
| 512 | 0.2256 ms | 0.2256 ms | 1.00x |
| 2K | 0.3030 ms | 0.2864 ms | 1.06x |
| 4K | 0.3535 ms | 0.2989 ms | 1.18x |
| 8K | 0.4808 ms | 0.3732 ms | 1.29x |
| 16K | 0.8685 ms | 0.5670 ms | 1.53x |

At 16K context, cooperative tiling reduced median
kernel latency by 34.72% and P95 latency by 35.99%.

These are isolated kernel measurements, not
end-to-end model speedups.

## Repository structure

    src/mtk/
        msl/                     Metal GPU kernels
        dense.py                 Dense attention
        paged.py                 Paged attention
        cache.py                 Page allocation
        device_cache.py          GPU-resident cache
        fused_quant.py           Fused quantization
        asymmetric_cache.py      Independent KV storage
        asymmetric_attention.py  Fused asymmetric attention
        asymmetric_dispatch.py   Profile-guided dispatch
        stable_dispatch.py       Validated tiled dispatch
        qwen_adapter.py          Pretrained integration
        qwen_forward.py          Last-token projection
        model.py                 Synthetic transformer
        tuning.py                Kernel autotuning
        reference.py             Correctness references

    tests/                       Regression tests
    benchmarks/                  Kernel benchmarks
    examples/                    Model evaluation and tuning
    results/                     Raw and summarized measurements
    docs/                        Architecture and analysis

## Reproduction

Run from the repository root on an Apple Silicon Mac.
Python 3.13 was used for the measured experiments.

### Environment

    python3.13 -m venv .venv
    .venv/bin/python -m pip install -r requirements-evaluation.txt
    .venv/bin/python -m pip check

### Hardware discovery

    make discover

### Regression tests

    make test

Expected result in the validated environment:
604 passing tests.

### Synthetic transformer

    PYTHONPATH=src .venv/bin/python examples/generate.py \
        --contexts 512 2048 4096 8192 \
        --steps 64 --repeats 3 --layers 4

### Asymmetric attention tuning

    PYTHONPATH=src .venv/bin/python examples/tune_asymmetric.py \
        --contexts 512 2048 4096 8192 16384 \
        --repeats 100 --tag reproduction

### Pretrained correctness smoke test

    PYTHONPATH=src .venv/bin/python examples/qwen_validate.py

### Final pretrained evaluation

    PYTHONPATH=src .venv/bin/python \
        examples/qwen_asymmetric_final.py \
        --contexts 4096 8192 16384 \
        --steps 128 --windows 3

Pretrained evaluation requires Qwen2.5-1.5B-Instruct
weights and WikiText-2. Initial execution may require
internet access to retrieve these resources.

HF_HUB_OFFLINE=1 can be used after the required
resources have been cached.

Run evaluation in a separate working copy if preserving
the original result files, since evaluation scripts
can overwrite existing CSV outputs.

## Evidence

- [Final evaluation](docs/FINAL_RESULTS.md)
- [Architecture](docs/architecture.md)
- [Performance analysis](docs/performance.md)
- [Asymmetric quantization study](docs/experiments/asymmetric_quantization.md)
- [Interview preparation](docs/interview_preparation.md)
- [Final pretrained CSV](results/qwen_asymmetric_final.csv)
- [Raw pretrained measurements](results/qwen_asymmetric_final_raw.csv)
- [Asymmetric tuning results](results/asymmetric_tuning_full.csv)
- [Paired kernel comparison](results/paired.json)
- [Roofline measurements](results/roofline.json)

## Limitations

- Validated on one Apple M4 system.
- Pretrained adapter supports batch size one.
- Custom pretrained path does not support chunked prefill.
- Trusted fast decode assumes finite model outputs.
- Quality evaluation uses sampled corpus windows,
  not the entire WikiText-2 test corpus.
- Teacher-forced agreement is not downstream task accuracy.
- Kernel tuning results are workload-specific.
- Native FP16 remains faster end-to-end.
- Dispatch profiles currently require a source checkout.
- Model and dataset revision hashes are not established
  in this README.

## Project status

Technical implementation and final evaluation complete.

Experimental branches and raw benchmark evidence are
preserved for reproducibility.

## Optimization history

The repository preserves experimental branches to
document engineering decisions, numerical validation,
performance trade-offs, and unsuccessful optimizations.

| Branch | Investigation | Outcome |
|---|---|---|
| optimization-v2 | Resident KV cache and fused quantization | Adopted |
| optimization-v3 | Numerically constrained cooperative tiling | Adopted |
| optimization-v4 | Scale-load hoisting | No meaningful speedup |
| optimization-v5 | Dual-input fused KV encoding | No meaningful speedup |
| optimization-v6 | Cache-update offset reuse | No meaningful speedup |
| optimization-v7 | Asymmetric INT8-key/INT4-value compression | Adopted |

Experimental changes were adopted only when they
satisfied the relevant correctness, performance,
and model-quality acceptance criteria.

The main branch contains the final validated implementation.
