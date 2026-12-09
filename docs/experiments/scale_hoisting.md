# Explicit Quantization Scale Hoisting

## Hypothesis

Reusing a quantization scale across aligned vector
components may reduce redundant scale loads.

## Method

- Apple M4 GPU
- INT4 and INT8 symmetric KV quantization
- Group sizes 16 and 32
- Context lengths 512 to 16384
- Identical Split-K, vector width and tile configuration
- Randomized paired execution order
- 100 timed repetitions per configuration
- Exact numerical output comparison

## Results

- 216/216 numerical equivalence tests passed.
- 631/631 total regression tests passed.
- 20 paired performance workloads evaluated.
- 4000 timed kernel executions.
- Maximum observed speedup: 1.034x.
- Accepted configurations: 0/20.

## Conclusion

Explicit scale hoisting did not provide a meaningful
performance improvement.

Compiler-level redundant-load elimination and cache
reuse are possible explanations, but neither was
directly verified through generated GPU machine code.

The optimization is not enabled in the validated runtime.
