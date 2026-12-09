"""Exact-workload selection from a correctness-gated local calibration."""
import json
import math
import os
import tempfile
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

DEFAULT = dict(splits=1, simdgroups=1, tile=4, width=1)


def valid(config, dimension, context, max_threads=256):
    if not isinstance(config, dict) or set(config) != set(DEFAULT):
        return False
    if any(type(v) is not int for v in config.values()):
        return False
    return (
        dimension in (64, 128, 256)
        and config['width'] in (1, 2, 4)
        and dimension % (32 * config['width']) == 0
        and config['simdgroups'] in (1, 2, 4, 8)
        and 32 * config['simdgroups'] <= max_threads
        and config['tile'] in (1, 2, 4, 8)
        and config['splits'] in (1, 2, 4, 8, 16)
        and config['splits'] <= context
    )


def candidates(dimension, context, intensity, ridge, max_threads=256):
    """Search parallelism first below the measured compute/bandwidth ridge."""
    splits = (16, 8, 4, 2, 1) if intensity < ridge else (1, 2, 4, 8, 16)
    seen = set()
    for s in splits:
        settings = [(1, 4, 1), (2, 2, 2), (4, 4, 1), (8, 8, 4), (8, 1, 1)]
        if intensity < ridge and s >= 8:
            # Spend the incremental budget on wide loads at higher parallelism.
            settings.extend([(1, 4, 4), (1, 8, 2), (2, 8, 4)])
        elif intensity >= ridge and s <= 2:
            settings.extend([(2, 8, 1), (4, 8, 2)])
        for groups, tile, width in settings:
            c = dict(splits=s, simdgroups=groups, tile=tile, width=width)
            if valid(c, dimension, context, max_threads) and tuple(c.values()) not in seen:
                yield c
                seen.add(tuple(c.values()))


@lru_cache(maxsize=1)
def hardware():
    import mlx.core as mx
    import platform
    info = mx.device_info()
    return (info['device_name'], info.get('architecture'), info.get('memory_size'),
            version('mlx'), platform.mac_ver()[0])


def workload(q, k, causal, ragged=False):
    return json.dumps([*hardware(), list(q.shape), list(k.shape), str(q.dtype),
                       bool(causal), bool(ragged)], separators=(',', ':'))


def winner(rows, dimension, context):
    eligible = [r for r in rows if r['passed'] and math.isfinite(r['median_ms'])
                and r['median_ms'] > 0 and valid(r['config'], dimension, context)]
    if not eligible:
        raise ValueError('No correct, valid timing samples')
    return min(eligible, key=lambda r: r['median_ms'])['config']


def save_database(path, entries):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(entries, f, indent=2, sort_keys=True)
        f.write('\n')
    os.replace(f.name, path)


class Dispatcher:
    def __init__(self, database):
        path = Path(database)
        self.entries = json.loads(path.read_text()) if path.exists() else {}

    def __call__(self, q, k, v, lengths=None, causal=True):
        from .dense import dense
        config = self.entries.get(workload(q, k, causal, lengths is not None), DEFAULT)
        if not valid(config, q.shape[-1], k.shape[-2]):
            config = DEFAULT
        return dense(q, k, v, lengths=lengths, causal=causal, variant='simd', **config)
