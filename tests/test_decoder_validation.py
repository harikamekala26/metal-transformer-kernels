"""Validate decoder inputs before mutating cache state."""

import mlx.core as mx
import pytest

from mtk.model import Decoder, ModelConfig


@pytest.fixture
def decoder():

    model = Decoder(
        ModelConfig(
            hidden_size=128,
            intermediate_size=256,
            layers=2,
            max_length=128
        )
    )

    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    return model


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend", ["fp16", "int8", "int4"]
)
def test_rejected_chunk_preserves_cache(
    decoder, backend
):

    caches = decoder.new_cache(backend)

    prompt = mx.zeros(
        (1, 16), dtype=mx.int32
    )

    mx.eval(
        decoder(prompt, caches, backend=backend)
    )

    with pytest.raises(
        ValueError, match="Chunked prefill"
    ):
        decoder(
            prompt,
            caches,
            offset=16,
            backend=backend
        )

    assert all(
        int(c.lengths[0]) == 16
        for c in caches
    )


@pytest.mark.gpu
def test_cache_count(decoder):

    caches = decoder.new_cache("fp16")

    with pytest.raises(
        ValueError, match="one cache per layer"
    ):
        decoder(
            mx.zeros((1, 1), dtype=mx.int32),
            caches[:-1],
            backend="fp16"
        )

    assert all(
        int(c.lengths[0]) == 0
        for c in caches
    )


@pytest.mark.gpu
def test_offset_mismatch(decoder):

    caches = decoder.new_cache("fp16")

    with pytest.raises(
        ValueError, match="offset mismatch"
    ):
        decoder(
            mx.zeros((1, 1), dtype=mx.int32),
            caches,
            offset=1,
            backend="fp16"
        )

    assert all(
        int(c.lengths[0]) == 0
        for c in caches
    )


@pytest.mark.gpu
def test_precision_mismatch(decoder):

    caches = decoder.new_cache("int8")

    with pytest.raises(
        ValueError, match="precision mismatch"
    ):
        decoder(
            mx.zeros((1, 1), dtype=mx.int32),
            caches,
            backend="int4"
        )


@pytest.mark.gpu
def test_capacity_validation(decoder):

    caches = decoder.new_cache("fp16")

    with pytest.raises(BufferError):
        decoder(
            mx.zeros((1, 129), dtype=mx.int32),
            caches,
            backend="fp16"
        )

    assert all(
        int(c.lengths[0]) == 0
        for c in caches
    )
