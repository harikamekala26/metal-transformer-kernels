"""Render figures from completed JSON files. Run from the repository root."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    args = p.parse_args()
    root = args.results
    get = lambda s: json.loads((root / f'{s}.json').read_text())
    sweep, tuning, pages = [get(s)['rows'] for s in ('sweep','tune','paged')]
    roof = get('roofline')['roofline']
    plt.rcParams.update({'font.size': 10,'axes.spines.top': False,'axes.spines.right': False,
                         'svg.fonttype':'none', 'svg.hashsalt':'mtk'})
    fig, (ax, bx) = plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for name, label in [('mlx-sdpa','MLX SDPA'),('mlx-grouped','MLX grouped'),('simd','Metal SIMD')]:
        rows = [r for r in sweep if r['name']==name and r['shape'][3]==1]
        x = [r['shape'][4] for r in rows]
        ax.plot(x,[r['median_ms'] for r in rows],'.-',label=label)
    ax.set(xlabel='Context length (shape varies)',ylabel='Median latency (ms)',
           xscale='log',yscale='log',title='Decode workloads')
    ax.legend(frameon=False)
    records = [r for r in pages if r['name']=='paged' and r['config']['page']==32 and r['config']['group']==32 and r['config']['width']==1]
    labels = [f"{r['config']['bits']}-bit" for r in records]
    bx.bar(labels,[r['median_ms'] for r in records],color=['#3b528b','#21918c','#5ec962'])
    bx.set(ylabel='Median latency (ms)',title='Paged decode · 4,096 tokens')
    for i,r in enumerate(records):
        bx.text(i,r['median_ms'],f"{r['packed']['actual_compression']:.2f}×",ha='center',va='bottom')
    bx.margins(y=.18)
    fig.savefig(root/'latency.svg',metadata={'Date':None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,4),layout='constrained')
    intensity = np.geomspace(.5,256,160)
    ax.loglog(intensity,np.minimum(roof['sustainable_GBs']*intensity,roof['gemm_GFLOPs']),
              label='Local add / FP16 GEMM envelope',color='black')
    for label, rows in [('Custom SIMD',[r for r in sweep if r['name']=='simd']),
                        ('MLX SDPA',[r for r in sweep if r['name']=='mlx-sdpa']),
                        ('Paged',records)]:
        ax.scatter([r['intensity'] for r in rows],[r['estimated_GFLOPs'] for r in rows],
                   alpha=.75,label=label)
    ax.set(xlabel='Estimated arithmetic intensity (FLOP / ideal byte)',
           ylabel='Estimated throughput (GFLOP/s)',title='Attention under a measured roofline')
    ax.legend(frameon=False)
    fig.savefig(root/'roofline.svg',metadata={'Date':None})
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.7),layout='constrained')
    for groups in (1,2,4,8):
        rows=[r for r in tuning if r['name']=='candidate' and r['config']['simdgroups']==groups]
        ax.scatter([r['config']['splits'] for r in rows],[r['median_ms'] for r in rows],
                   label=f'{groups} SIMDgroup(s)',alpha=.7)
    ax.set(xlabel='KV partitions', ylabel='Median latency (ms)',title='4,096-token configuration search',
           xticks=[1,2,4,8,16],yscale='log')
    ax.legend(frameon=False)
    fig.savefig(root/'search.svg',metadata={'Date':None})


if __name__=='__main__':
    main()
