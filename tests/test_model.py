import numpy as np
import pytest
import mlx.core as mx

from mtk.model import Decoder, ModelConfig
from mtk.dispatch import AttentionDispatcher


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend,tolerance",
    [
        ("mlx_static", 0.005),
        ("fp16", 0.005),
        ("int8", 0.025),
        ("int4", 0.20),
    ]
)
def test_decoder(backend, tolerance):
    mx.random.seed(42)

    cfg = ModelConfig(
        hidden_size=256,
        intermediate_size=768,
        layers=2,
        max_length=1024
    )

    model = Decoder(cfg)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    dispatcher = AttentionDispatcher(
        "results/cooperative_gqa.csv"
    )

    reference = model.new_cache("mlx")
    candidate = model.new_cache(backend)

    prompt = mx.random.randint(
        0, cfg.vocab_size, (1, 512)
    )

    a = model(prompt, reference, backend="mlx")

    b = model(
        prompt, candidate,
        backend=backend,
        dispatcher=dispatcher
    )

    mx.eval(a, b)

    np.testing.assert_allclose(
        np.array(a),
        np.array(b),
        atol=0.005,
        rtol=0.005
    )

    errors = []

    for step in range(16):
        # Teacher-forced tokens isolate numerical drift.
        token = mx.argmax(a, axis=-1)

        a = model(
            token, reference,
            offset=512+step,
            backend="mlx"
        )

        b = model(
            token, candidate,
            offset=512+step,
            backend=backend,
            dispatcher=dispatcher
        )

        mx.eval(a, b)

        x = np.array(a).astype(np.float32)
        y = np.array(b).astype(np.float32)

        assert np.isfinite(y).all()

        error = (
            np.linalg.norm(x-y) /
            max(np.linalg.norm(x), 1e-8)
        )

        errors.append(error)

        assert error < tolerance, (
            backend, step, error
        )

    print(
        f"{backend}: "
        f"Mean relative L2={np.mean(errors):.6f}, "
        f"Max={np.max(errors):.6f}"
    )


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["fp16", "int8", "int4"])
def test_trusted_lazy_decoder(backend):
    mx.random.seed(42)

    cfg = ModelConfig(
        hidden_size=256,
        intermediate_size=768,
        layers=2,
        max_length=1024
    )

    model = Decoder(cfg)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    dispatcher = AttentionDispatcher(
        "results/cooperative_gqa.csv"
    )

    safe = model.new_cache(backend)

    fast = model.new_cache(
        backend, trusted_lazy=True
    )

    prompt = mx.random.randint(
        0, cfg.vocab_size, (1, 512)
    )

    a = model(
        prompt, safe,
        backend=backend,
        dispatcher=dispatcher
    )

    b = model(
        prompt, fast,
        backend=backend,
        dispatcher=dispatcher
    )

    mx.eval(a, b)

    np.testing.assert_allclose(
        np.array(a), np.array(b),
        atol=0.005, rtol=0.005
    )

    for step in range(64):
        token = mx.argmax(a, axis=-1)

        a = model(
            token, safe,
            offset=512+step,
            backend=backend,
            dispatcher=dispatcher
        )

        b = model(
            token, fast,
            offset=512+step,
            backend=backend,
            dispatcher=dispatcher
        )

        mx.eval(a, b)

        assert np.isfinite(np.array(b)).all()

        np.testing.assert_allclose(
            np.array(a),
            np.array(b),
            atol=0.005,
            rtol=0.005
        )

    for cache in fast:
        assert int(cache.lengths[0]) == 576
