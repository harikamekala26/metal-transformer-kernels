"""Wall-clock measurements including Python dispatch, allocation and GPU completion."""
import time

import mlx.core as mx
import numpy as np


def measure(fn, samples=21, warmup=3):
    def once():
        start = time.perf_counter_ns()
        result = fn()
        if isinstance(result, mx.array):
            mx.eval(result)
            mx.synchronize()
        return (time.perf_counter_ns() - start) * 1e-6, result

    mx.synchronize()
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    first, result = once()
    del result
    for _ in range(warmup):
        once()
    times = [once()[0] for _ in range(samples)]
    med, p95, p99 = np.percentile(times, [50, 95, 99]).tolist()
    return dict(first_ms=first, samples_ms=times, median_ms=med, p95_ms=p95,
                p99_ms=p99, active_before_bytes=active,
                peak_extra_bytes=max(0, mx.get_peak_memory() - active))


def microbench(samples):
    # Arrays exceed typical on-chip cache sizes. Two input reads and one write.
    a = mx.random.normal((16 * 1024**2,))
    b = mx.random.normal(a.shape)
    x = mx.random.normal((2048,2048)).astype(mx.float16)
    y = mx.random.normal(x.shape).astype(mx.float16)
    mx.eval(a,b,x,y)
    add = measure(lambda: a + b, samples)
    gemm = measure(lambda: x @ y, samples)
    bw = 3*a.nbytes / (add['median_ms'] * 1e6)
    compute = 2*x.shape[0]**3 / (gemm['median_ms'] * 1e6)
    return dict(add=add, gemm=gemm, add_elements=a.size, gemm_n=x.shape[0],
                sustainable_GBs=bw, gemm_GFLOPs=compute, ridge=compute/bw)
