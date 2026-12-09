"""Validate unsupported Qwen attention inputs."""

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm")

from mlx_lm.models import qwen2
from mtk.qwen_adapter import (
    MetalQwenCache,
    metal_qwen_attention
)


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize("mode", ["masked", "chunked"])
def test_rejected_input_preserves_cache(bits, mode):

    cache = MetalQwenCache(
        max_length=128,
        bits=bits
    )

    kv = mx.zeros(
        (16, 2, 128),
        dtype=mx.float16
    )

    cache.resident.append(0, kv, kv)

    length = 1 if mode == "masked" else 4

    x = mx.zeros(
        (1, length, 1536),
        dtype=mx.float16
    )

    mask = (
        mx.ones((1, 17), dtype=mx.bool_)
        if mode == "masked"
        else None
    )

    message = (
        "unmasked KV cache"
        if mode == "masked"
        else "Chunked prefill"
    )

    with metal_qwen_attention():

        with pytest.raises(ValueError, match=message):

            qwen2.Attention.__call__(
                object(),
                x,
                mask=mask,
                cache=cache
            )

    assert cache.offset == 16


def test_attention_restored_after_exception():

    original = qwen2.Attention.__call__

    with pytest.raises(RuntimeError):

        with metal_qwen_attention():
            raise RuntimeError("test exception")

    assert qwen2.Attention.__call__ is original
