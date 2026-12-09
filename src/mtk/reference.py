"""Grouped attention oracles. Inputs use (batch, head, sequence, feature)."""
import numpy as np


def _shape(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("expected rank-four Q and equal K,V shapes")
    b, h, t, d = q.shape
    bk, g, n, dk = k.shape
    if min(b, h, t, d, g, n) < 1 or (b, d) != (bk, dk) or h % g:
        raise ValueError("incompatible batch, head count or feature dimension")
    return b, g, h // g, t, n, d


def _lengths(lengths, b, t, n, causal):
    lengths = np.full(b, n) if lengths is None else np.asarray(lengths)
    if (lengths.shape != (b,) or lengths.dtype.kind not in 'iu'
            or np.any(lengths < (t if causal else 1)) or np.any(lengths > n)):
        raise ValueError("invalid valid-prefix lengths")
    return lengths.astype(np.int32)


def numpy_attention(q, k, v, lengths=None, causal=True):
    b, g, r, t, n, d = _shape(q, k, v)
    lengths = _lengths(lengths, b, t, n, causal)
    qg = q.astype(np.float64).reshape(b, g, r*t, d)
    s = (qg @ k.astype(np.float64).swapaxes(-1, -2)).reshape(b, g, r, t, n) / np.sqrt(d)
    ends = lengths[:, None] - t + 1 + np.arange(t) if causal else lengths[:, None]
    s = np.where(np.arange(n) < ends[:, None, None, :, None], s, -np.inf)
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return (p.reshape(b, g, r*t, n) @ v.astype(np.float64)).reshape(q.shape)


def _mask(mx, lengths, t, n, causal):
    ends = lengths[:, None] - t + 1 + mx.arange(t) if causal else lengths[:, None]
    return mx.arange(n) < ends[:, None, :, None]


def mlx_attention(q, k, v, lengths=None, causal=True):
    import mlx.core as mx
    b, g, r, t, n, d = _shape(q, k, v)
    qg = q.astype(mx.float32).reshape(b, g, r*t, d)
    s = (qg @ k.astype(mx.float32).swapaxes(-1, -2)).reshape(b, g*r, t, n) * d**-0.5
    if lengths is not None or causal and t > 1:
        lens = mx.array(_lengths(lengths, b, t, n, causal))
        s = mx.where(_mask(mx, lens, t, n, causal), s, -float("inf"))
    p = mx.softmax(s, axis=-1).reshape(b, g, r*t, n)
    return (p @ v.astype(mx.float32)).reshape(q.shape).astype(q.dtype)


def sdpa(q, k, v, lengths=None, causal=True):
    import mlx.core as mx
    b, _, _, t, n, d = _shape(q, k, v)
    mask = None
    if lengths is not None or causal and t > 1:
        lens = mx.array(_lengths(lengths, b, t, n, causal))
        mask = _mask(mx, lens, t, n, causal)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5, mask=mask)


def errors(actual, expected):
    a, b = (np.asarray(x).astype(np.float64).ravel() for x in (actual, expected))
    delta = a - b
    return dict(max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(b), 1e-30)),
                cosine=float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30)))
