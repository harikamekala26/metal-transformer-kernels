# Shared Cache-Update Offsets

## Hypothesis

Reusing one MLX offset tensor across payload and scale
slice updates may reduce graph-construction overhead.

## Method

- Apple M4 GPU, MLX 0.32.5
- FP16, INT8 and INT4 caches
- Context lengths 512, 4096, 8192 and 16384
- Safe eager and trusted lazy execution
- 20 warmup and 100 timed updates per variant
- Randomized paired execution
- Exact cache payload and metadata comparisons

## Results

- 415 baseline regression tests passed.
- 24 paired workloads evaluated.
- 4800 timed cache updates.
- All cache-content comparisons passed.
- Maximum observed speedup: 1.016x.
- Accepted workloads: 0/24.

## Conclusion

Offset reuse did not provide a meaningful performance
improvement. The existing cache update implementation
remains the validated runtime.
