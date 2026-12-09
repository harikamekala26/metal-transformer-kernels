"""Interleaved verification of close comparisons. Reuses the same cache and inputs."""
import argparse
import shlex
import sys
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from run import FOCUS, inputs, thermal
from mtk.cache import PagedCache
from mtk.dense import dense
from mtk.paged import paged_attention
from mtk.reference import errors, sdpa
from mtk.tuning import Dispatcher, hardware, save_database, valid, workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--samples', type=int, default=61)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('need at least two repetitions')
    qh,kh,vh = inputs(FOCUS,27)
    q,k,v = map(mx.array,(qh,kh,vh))
    cache = PagedCache(1,8,128,4096,page_size=32)
    cache.append(0,kh[0].transpose(1,0,2),vh[0].transpose(1,0,2))
    snapshot = cache.to_device()
    mx.eval(q,k,v,snapshot.keys,snapshot.values,snapshot.table,snapshot.lengths)
    dispatch = Dispatcher(args.output / 'tuned.json')
    key = workload(q,k,True)
    if not valid(dispatch.entries.get(key),q.shape[-1],k.shape[-2]):
        raise ValueError('Run the focus tune on this machine before the paired experiment')
    methods = {
        'sdpa': lambda: sdpa(q,k,v),
        'tuned': lambda: dispatch(q,k,v),
        'fixed': lambda: dense(q,k,v),
        'physical-linear': lambda: paged_attention(q,snapshot,linear_pages=True),
        'page-table': lambda: paged_attention(q,snapshot),
    }
    reference = np.asarray(sdpa(q,k,v))
    results = {}
    for name, fn in methods.items():
        err = errors(fn(),reference)
        if err['relative_l2'] > .003:
            raise ValueError(f'{name} disagrees with reference')
        for _ in range(3):
            mx.eval(fn())
        results[name] = dict(samples_ms=[],errors=err)
    mx.synchronize()
    start_state = thermal()
    rng = np.random.default_rng(27)
    order = []
    for _ in range(args.samples):
        order.append(rng.permutation(list(methods)).tolist())
        for name in order[-1]:
            start = perf_counter_ns()
            mx.eval(methods[name]())
            mx.synchronize()
            results[name]['samples_ms'].append((perf_counter_ns()-start)*1e-6)
    for r in results.values():
        med,p95,p99 = np.percentile(r['samples_ms'],[50,95,99]).tolist()
        r.update(median_ms=med,p95_ms=p95,p99_ms=p99)
    save_database(args.output / 'paired.json',
                  dict(hardware=hardware(),shape=FOCUS,command=shlex.join([sys.executable,*sys.argv]),
                       seed=27,order=order,thermal_start=start_state,thermal_end=thermal(),methods=results))
    for name,row in results.items():
        print(name, row['median_ms'], row['p95_ms'], row['p99_ms'])


if __name__=='__main__':
    main()
