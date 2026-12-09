"""Run an adaptive Apple GPU attention experiment from the repository root."""
import argparse
from dataclasses import replace
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import measure, microbench
from mtk.reference import errors, mlx_attention, numpy_attention, sdpa
from mtk.tuning import DEFAULT, Dispatcher, candidates, hardware, save_database, winner, workload

# (batch, query heads, KV heads, queries, context, dimension)
FOCUS = (1, 32, 8, 1, 4096, 128)
SHAPES = [
    (1, 8, 8, 1, 128, 64), (2, 8, 2, 1, 512, 128),
    (4, 8, 1, 1, 1024, 256), (8, 8, 2, 1, 2048, 64),
    FOCUS, (1, 16, 4, 1, 8192, 128), (1, 8, 1, 1, 16384, 64),
    (1, 8, 2, 63, 127, 64),
]


def thermal():
    proc = subprocess.run(['pmset', '-g', 'therm'], capture_output=True, text=True)
    return proc.stdout.strip()


def inputs(shape, seed):
    b, h, g, m, n, d = shape
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(s, dtype=np.float32).astype('float16') for s in
            ((b,h,m,d), (b,g,n,d), (b,g,n,d))]


class Experiment:
    def __init__(self, args):
        self.args = args
        self.path = Path(args.output)
        self.path.mkdir(parents=True, exist_ok=True)
        self.data = dict(hardware=hardware(), device=mx.device_info(), seed=args.seed,
                         platform=platform.platform(), started=datetime.now(timezone.utc).isoformat(),
                         command=shlex.join([sys.executable, *sys.argv]),
                         warmup=args.warmup, samples=args.samples, thermal_start=thermal(), rows=[])

    def write(self):
        save_database(self.path / (self.args.mode + '.json'), self.data)

    def record(self, name, fn, shape, reference, *, config=None, packed=None,
               quant_ref=None, rel_limit=.003):
        b,h,g,m,n,d = shape
        # The causal prefill is bottom-right aligned. Count valid attention pairs.
        flops = 4*b*h*d*(m*n - m*(m-1)//2)
        # Common ideal one-read KV + one read/write Q/O. Traffic is modeled.
        nbytes = (4*b*g*n*d if packed is None else packed['device_array_bytes']) + 4*b*h*m*d
        row = measure(fn, self.args.samples, self.args.warmup)
        got = fn()
        err = errors(got, reference)
        kernel_error = err if quant_ref is None else errors(got, quant_ref)
        passed = bool(kernel_error['relative_l2'] <= rel_limit and kernel_error['cosine'] >= .9999)
        row.update(name=name, shape=shape, config=config or {}, packed=packed,
                   passed=passed, vs_fp16=err, vs_storage=kernel_error,
                   ideal_bytes=nbytes, attention_flops=flops, intensity=flops/nbytes,
                   effective_GBs=nbytes/(row['median_ms']*1e6),
                   estimated_GFLOPs=flops/(row['median_ms']*1e6))
        self.data['rows'].append(row)
        self.write()
        print(name, shape, config or '', round(row['median_ms'], 4), passed, flush=True)
        return row

    def dense(self, shape, tune=False):
        from mtk.dense import dense
        host = inputs(shape, self.args.seed)
        q,k,v = map(mx.array, host)
        mx.eval(q,k,v)
        ref = np.asarray(sdpa(q,k,v,causal=True))
        if tune:
            ridge = json.loads((self.path / 'roofline.json').read_text())['roofline']['ridge']
            b,h,g,m,n,d = shape
            intensity = 4*b*h*m*n*d / (4*b*g*n*d + 4*b*h*m*d)
            configs = list(candidates(d, n, intensity, ridge))
            if shape != FOCUS:
                # Screen a smaller set for each secondary shape.
                configs = [c for c in configs if c['simdgroups'] == 1 and c['width'] == 1]
            np.random.default_rng(self.args.seed).shuffle(configs)
            rows = [self.record('candidate', lambda: dense(q,k,v,**config),
                                shape, ref, config=config) for config in configs]
            best = winner(rows, d, n)
            db = self.path / 'tuned.json'
            entries = Dispatcher(db).entries
            entries[workload(q,k,True)] = best
            save_database(db, entries)
            self.record('fixed-retest', lambda: dense(q,k,v,**DEFAULT), shape, ref, config=DEFAULT)
            dispatch = Dispatcher(db)
            self.record('tuned-retest', lambda: dispatch(q,k,v), shape, ref, config=best)
            return
        self.record('mlx-sdpa', lambda: sdpa(q,k,v,causal=True), shape, ref)
        self.record('mlx-grouped', lambda: mlx_attention(q,k,v,causal=True), shape, ref)
        splits = 8 if shape[4] >= 512 else 1
        self.record('simd', lambda: dense(q,k,v,splits=splits), shape, ref, config=dict(DEFAULT,splits=splits))
        if shape == FOCUS or shape == SHAPES[0] or shape[-3] > 1:
            stages = ['materialized'] if shape == FOCUS else ['materialized','online','tiled']
            if shape[3] > 1:
                stages.append('prefill')
            for stage in stages:
                self.record(stage, lambda: dense(q,k,v,variant=stage), shape, ref)
            def expanded():
                ratio = shape[1]//shape[2]
                return mlx_attention(q,mx.repeat(k,ratio,axis=1),mx.repeat(v,ratio,axis=1))
            self.record('mlx-expanded', expanded, shape, ref)
        if shape == SHAPES[0] or shape[-3] > 1:
            self.record('numpy', lambda: numpy_attention(*host,causal=True), shape, ref)

    def paged(self):
        from mtk.cache import PagedCache
        from mtk.paged import paged_attention, unpack_device
        from mtk.dense import dense
        b,h,g,m,n,d = shape = FOCUS
        host = inputs(shape, self.args.seed)
        q,k,v = map(mx.array,host)
        ref = np.asarray(sdpa(q,k,v))
        self.record('dense-simd', lambda: dense(q,k,v,splits=8), shape, ref)
        for bits in (16,8,4):
            for page,group in [(16,32),(32,32),(64,32)] + ([(32,64)] if bits != 16 else []):
                cache = PagedCache(b,g,d,n,page_size=page,bits=bits,group_size=group)
                for i in range(b):
                    cache.append(i,host[1][i].transpose(1,0,2),host[2][i].transpose(1,0,2))
                dev = cache.to_device()
                mx.eval(dev.keys,dev.values,dev.key_scales,dev.value_scales,dev.table,dev.lengths)
                qref = np.asarray(sdpa(q,*[mx.array(t).astype(mx.float16) for t in cache.dense()]))
                storage = cache.memory_report()
                cfg = dict(bits=bits,page=page,group=group,splits=8)
                for width in ([1,2,4] if page==32 and group==32 else [1]):
                    self.record('paged', lambda: paged_attention(q,dev,splits=8,vector_width=width),
                                shape,ref,packed=storage,quant_ref=qref,
                                config=dict(cfg, width=width))
                if page==32 and group==32 and bits != 16:
                    self.record('unpack+dense', lambda: dense(q,*unpack_device(dev),splits=8),
                                shape,ref,packed=storage,quant_ref=qref,config=cfg)
                    def separate():
                        # Materialize physical slabs while keeping the page lookup and launch fixed.
                        def decode(data, scales):
                            if bits == 4:
                                codes = mx.stack([data & 15, data >> 4], axis=-1)
                                data = (codes.reshape(*data.shape[:-1],d) ^ 8).astype(mx.int8)-8
                            groups = data.astype(mx.float32).reshape(*scales.shape,group)
                            return (groups * scales[...,None]).reshape(data.shape).astype(mx.float16)
                        fp = replace(dev, keys=decode(dev.keys,dev.key_scales),
                                     values=decode(dev.values,dev.value_scales), bits=16)
                        return paged_attention(q,fp,splits=8)
                    self.record('dequant+same-paged', separate, shape,ref,packed=storage,
                                quant_ref=qref,config=cfg)
        for bits in (16,8,4):
            eligible = [r for r in self.data['rows'] if r['name']=='paged' and r['passed']
                        and r['config']['bits']==bits]
            if not eligible:
                raise ValueError('No eligible paged candidates')
            best = min(eligible,key=lambda row: row['median_ms'])
            self.data.setdefault('best_by_storage',{})[bits] = best['config']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['roofline','sweep','tune','dispatch','paged'])
    p.add_argument('--output', default='results')
    p.add_argument('--samples', type=int, default=21)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--seed', type=int, default=27)
    args = p.parse_args()
    if args.samples < 2 or args.warmup < 1:
        p.error('need at least two samples and one warmup')
    mx.set_default_device(mx.gpu)
    mx.random.seed(args.seed)
    exp = Experiment(args)
    if args.mode == 'roofline':
        exp.data['roofline'] = microbench(args.samples)
    elif args.mode == 'paged':
        exp.paged()
    elif args.mode == 'tune':
        exp.dense(FOCUS, tune=True)
    elif args.mode == 'dispatch':
        for shape in SHAPES:
            if shape != FOCUS:
                exp.dense(shape, tune=True)
    else:
        for shape in SHAPES:
            exp.dense(shape)
            mx.clear_cache()
    exp.data['thermal_end'] = thermal()
    exp.write()
    if any(not r['passed'] for r in exp.data['rows']):
        raise SystemExit('Candidate failed numerical check; inspect raw output')


if __name__ == '__main__':
    main()
