"""First-call and synchronized steady-state baseline before kernel tuning."""
import json
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
from mtk.reference import sdpa, errors, numpy_attention

rng = np.random.default_rng(113)
host = [rng.standard_normal(s).astype(np.float16) for s in
        [(1,32,1,128), (1,8,4096,128), (1,8,4096,128)]]
q,k,v = map(mx.array,host)
mx.eval(q,k,v)
samples = []
for i in range(36):
    start = time.perf_counter_ns()
    out = sdpa(q,k,v)
    mx.eval(out)
    mx.synchronize()
    samples.append((time.perf_counter_ns()-start)/1e6)
record = dict(command="PYTHONPATH=src .venv/bin/python scripts/baseline.py", seed=113,
              shapes=[a.shape for a in host], dtype="float16", first_ms=samples[0],
              warmup_ms=samples[1:6], steady_ms=samples[6:],median_ms=float(np.median(samples[6:])),
              errors=errors(out,numpy_attention(*host)))
Path("results/baseline.json").write_text(json.dumps(record,indent=2)+"\n")
print(record["median_ms"], record["errors"])
