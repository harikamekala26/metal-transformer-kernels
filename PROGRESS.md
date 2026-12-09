# Project status
Started from an empty main branch. Discovery confirms an M4 MacBook Air, ten GPU cores and 16 GB memory. No standalone metal compiler in active command line tools. Environment and GPU probe pending. Dense, paged and evaluation components assigned independent owners.

Milestones 1–4 validated on physical Metal. MLX 0.32.5 SIMD smoke test passed in the isolated Python 3.13 environment. Baseline median 0.947 ms (30 samples). Dense suite 32 passed including offset views. Paged cache passed five CPU and seven GPU cases. Tuning, decoder and final integration review in progress.
