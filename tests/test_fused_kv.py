import numpy as np
import pytest
import mlx.core as mx

from mtk.fused_quant import encode
from mtk.fused_kv import encode_kv


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [16, 32, 64, 128])
@pytest.mark.parametrize("tokens", [1, 16, 127, 512])
@pytest.mark.parametrize("heads", [2, 8])
def test_dual_encoder(bits, group, tokens, heads):

    rng = np.random.default_rng(42)

    shape = (tokens, heads, 128)

    k = rng.normal(size=shape).astype(np.float16)
    v = rng.normal(size=shape).astype(np.float16)

    k[0, 0, :] = 0
    v[0, 0, 0] = 65504
    v[0, 0, 1] = -65504
    v[0, 1, 0] = np.float16(2**-24)

    k = mx.array(k)
    v = mx.array(v)

    kp, ks = encode(k, bits, group)
    vp, vs = encode(v, bits, group)

    expected = (kp, ks, vp, vs)

    actual = encode_kv(k, v, bits, group)

    mx.eval(*expected, *actual)

    for a, b in zip(expected, actual):

        assert a.shape == b.shape
        assert a.dtype == b.dtype

        np.testing.assert_array_equal(
            np.array(a),
            np.array(b)
        )


@pytest.mark.parametrize("bits", [4, 8])
def test_noncontiguous_inputs(bits):

    rng = np.random.default_rng(42)

    k = mx.array(
        rng.normal(
            size=(2, 16, 128)
        ).astype(np.float16)
    ).transpose(1, 0, 2)

    v = k * -0.75

    expected = (
        *encode(k, bits, 32),
        *encode(v, bits, 32)
    )

    actual = encode_kv(k, v, bits, 32)

    mx.eval(*expected, *actual)

    for a, b in zip(expected, actual):
        np.testing.assert_array_equal(
            np.array(a), np.array(b)
        )


@pytest.mark.parametrize("bits", [4, 8])
def test_empty_input(bits):

    x = mx.zeros(
        (0, 2, 128),
        dtype=mx.float16
    )

    outputs = encode_kv(x, x, bits, 32)

    assert len(outputs) == 4

    for output in outputs:
        assert output.size == 0


def test_invalid_shape():

    k = mx.zeros((1, 2, 128))
    v = mx.zeros((2, 2, 128))

    with pytest.raises(ValueError):
        encode_kv(k, v, 4, 32)


def test_invalid_group():

    x = mx.zeros((1, 2, 128))

    with pytest.raises(ValueError):
        encode_kv(x, x, 4, 7)
