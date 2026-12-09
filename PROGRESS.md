# Project status
Started from an empty main branch. Discovery confirms an M4 MacBook Air, ten GPU cores and 16 GB memory. No standalone metal compiler in active command line tools. Environment and GPU probe pending. Dense, paged and evaluation components assigned independent owners.

Milestones 1–4 validated on physical Metal. MLX 0.32.5 SIMD smoke test passed in the isolated Python 3.13 environment. Baseline median 0.947 ms (30 samples). Dense suite 32 passed including offset views. Paged cache passed five CPU and seven GPU cases. Tuning, decoder and final integration review in progress.

## Final completion

All planned technical milestones are complete.

- Dense and compressed Metal attention validated.
- GPU-resident paged KV cache implemented.
- Fused INT8/INT4 quantization implemented.
- Hardware roofline and autotuning completed.
- Synthetic transformer integrated.
- Pretrained Qwen2.5-1.5B integrated.
- Mixed-precision sensitivity evaluated.
- Asymmetric INT8-key/INT4-value cache implemented.
- Numerically constrained cooperative tiling validated.
- Final held-out pretrained evaluation completed.
- 604 regression tests passed.
- Raw benchmark evidence committed.
- Final architecture and performance documented.

Final asymmetric results:

- 56.58% lower allocated KV memory at 16K.
- 0.15% aggregate perplexity degradation.
- 96.96% teacher-forced prediction agreement.
- 1.532x isolated asymmetric kernel speedup at 16K.

Technical implementation is frozen.
No further optimization experiments are required
for this release.
