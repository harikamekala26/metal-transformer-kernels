"""Llama-style decoder for attention backend evaluation."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .device_cache import ResidentPagedCache
from .paged import paged_attention
from .dispatch import AttentionDispatcher


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 4096
    hidden_size: int = 1024
    intermediate_size: int = 2816
    layers: int = 4
    query_heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    max_length: int = 8192
    page_size: int = 64
    group_size: int = 32


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        qdim = cfg.query_heads * cfg.head_dim
        kdim = cfg.kv_heads * cfg.head_dim

        self.q_proj = nn.Linear(
            cfg.hidden_size, qdim, bias=False
        )
        self.k_proj = nn.Linear(
            cfg.hidden_size, kdim, bias=False
        )
        self.v_proj = nn.Linear(
            cfg.hidden_size, kdim, bias=False
        )
        self.o_proj = nn.Linear(
            qdim, cfg.hidden_size, bias=False
        )

        self.rope = nn.RoPE(
            cfg.head_dim, traditional=False
        )

    def __call__(
        self, x, state, offset,
        backend, dispatcher=None
    ):
        c = self.cfg
        b, n, _ = x.shape

        q = self.q_proj(x).reshape(
            b, n, c.query_heads, c.head_dim
        ).transpose(0, 2, 1, 3)

        k = self.k_proj(x).reshape(
            b, n, c.kv_heads, c.head_dim
        ).transpose(0, 2, 1, 3)

        v = self.v_proj(x).reshape(
            b, n, c.kv_heads, c.head_dim
        ).transpose(0, 2, 1, 3)

        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        scale = c.head_dim ** -0.5

        if backend == "mlx_static":
            end = offset + n

            if end > c.max_length:
                raise BufferError("Cache capacity exceeded")

            indices = mx.array([offset], dtype=mx.int32)

            state[0] = mx.slice_update(
                state[0], k, indices, axes=(2,)
            )

            state[1] = mx.slice_update(
                state[1], v, indices, axes=(2,)
            )

            out = mx.fast.scaled_dot_product_attention(
                q,
                state[0][:, :, :end, :],
                state[1][:, :, :end, :],
                scale=scale,
                mask="causal" if n > 1 else None
            )

        elif backend == "mlx":
            if state[0] is not None:
                k = mx.concatenate(
                    [state[0], k], axis=2
                )
                v = mx.concatenate(
                    [state[1], v], axis=2
                )

            state[0], state[1] = k, v

            out = mx.fast.scaled_dot_product_attention(
                q, k, v,
                scale=scale,
                mask="causal" if n > 1 else None
            )

        else:
            if n > 1 and offset != 0:
                raise ValueError(
                    "Chunked prefill not supported"
                )

            for i in range(b):
                state.append(
                    i,
                    k[i].transpose(1, 0, 2),
                    v[i].transpose(1, 0, 2)
                )

            if n > 1:
                # Identical FP16 prefill for all backends.
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v,
                    scale=scale,
                    mask="causal"
                )

            else:
                snapshot = state.to_device()

                if dispatcher is not None:
                    out = dispatcher(q, snapshot)
                else:
                    out = paged_attention(q, snapshot)

        out = out.transpose(0, 2, 1, 3).reshape(
            b, n, -1
        )

        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.attn_norm = nn.RMSNorm(cfg.hidden_size)
        self.attn = Attention(cfg)

        self.ffn_norm = nn.RMSNorm(cfg.hidden_size)

        self.gate = nn.Linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            bias=False
        )

        self.up = nn.Linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            bias=False
        )

        self.down = nn.Linear(
            cfg.intermediate_size,
            cfg.hidden_size,
            bias=False
        )

    def __call__(
        self, x, state, offset,
        backend, dispatcher
    ):
        x = x + self.attn(
            self.attn_norm(x),
            state, offset,
            backend, dispatcher
        )

        h = self.ffn_norm(x)

        return x + self.down(
            nn.silu(self.gate(h)) * self.up(h)
        )


class Decoder(nn.Module):
    def __init__(self, cfg=ModelConfig()):
        super().__init__()

        self.cfg = cfg
        self.embedding = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size
        )

        self.layers = [
            TransformerBlock(cfg)
            for _ in range(cfg.layers)
        ]

        self.norm = nn.RMSNorm(cfg.hidden_size)

        self.lm_head = nn.Linear(
            cfg.hidden_size,
            cfg.vocab_size,
            bias=False
        )

    def new_cache(
        self, backend, batch_size=1,
        *, trusted_lazy=False
    ):
        c = self.cfg

        if backend == "mlx_static":
            shape = (
                batch_size,
                c.kv_heads,
                c.max_length,
                c.head_dim
            )

            return [
                [
                    mx.zeros(shape, dtype=mx.float16),
                    mx.zeros(shape, dtype=mx.float16)
                ]
                for _ in self.layers
            ]

        if backend == "mlx":
            return [
                [None, None]
                for _ in self.layers
            ]

        bits = {
            "fp16": 16,
            "int8": 8,
            "int4": 4
        }[backend]

        caches = [
            ResidentPagedCache(
                batch_size,
                c.kv_heads,
                c.head_dim,
                c.max_length,
                page_size=c.page_size,
                bits=bits,
                group_size=c.group_size
            )
            for _ in self.layers
        ]

        if trusted_lazy:
            for cache in caches:
                cache.validate_values = False
                cache.eager_updates = False

        return caches

    def __call__(
        self, tokens, caches,
        offset=0, backend="mlx",
        dispatcher=None
    ):
        if backend not in (
            "mlx", "mlx_static", "fp16", "int8", "int4"
        ):
            raise ValueError("Unsupported backend")

        if tokens.ndim != 2 or min(tokens.shape) <= 0:
            raise ValueError("Invalid token shape")

        if len(caches) != len(self.layers):
            raise ValueError("Expected one cache per layer")

        batch, length = tokens.shape

        if offset < 0:
            raise ValueError("Invalid cache offset")

        if offset + length > self.cfg.max_length:
            raise BufferError("Cache capacity exceeded")

        if backend in ("fp16", "int8", "int4"):

            if offset and length > 1:
                raise ValueError(
                    "Chunked prefill not supported"
                )

            expected_bits = {
                "fp16": 16,
                "int8": 8,
                "int4": 4
            }[backend]

            for state in caches:

                if not isinstance(state, ResidentPagedCache):
                    raise ValueError("Invalid cache type")

                if state.bits != expected_bits:
                    raise ValueError("Cache precision mismatch")

                if len(state.lengths) != batch:
                    raise ValueError("Cache batch mismatch")

                if not (state.lengths == offset).all():
                    raise ValueError("Cache offset mismatch")

        x = self.embedding(tokens)

        for layer, state in zip(
            self.layers, caches
        ):
            x = layer(
                x, state, offset,
                backend, dispatcher
            )

        # Only the last token is needed for generation.
        return self.lm_head(
            self.norm(x[:, -1:, :])
        )
