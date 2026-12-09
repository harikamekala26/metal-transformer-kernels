# Dual-Input Fused KV Quantization

## Hypothesis

Combining key and value quantization into one Metal
kernel invocation without concatenation may reduce
autoregressive decoding overhead.

## Method

- Apple M4 GPU, MLX 0.32.5
- INT4 and INT8 symmetric quantization
- Group sizes 16, 32 and 64
- Two and eight KV heads
- Token counts 1, 16, 128, 512 and 4096
- Randomized paired execution
- 100 timed repetitions per configuration
- Exact payload and scale comparisons

## Results

- 70/70 new correctness tests passed.
- 485/485 total regression tests passed.
- 60 paired workloads evaluated.
- 12000 timed encoder executions.
- Median single-token speedup: 1.0127x.
- Accepted configurations: 0/60.
- Largest observed latency regression: approximately 30.8%.

## Conclusion

Dual-input fusion preserved numerical correctness
but did not deliver meaningful performance gains.

The existing separate SIMDgroup encoders remain
the preferred implementation.

Potential causes include scheduling behavior,
resource pressure and additional indexing overhead.
These explanations have not been profiler-verified.
