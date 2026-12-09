"""Regression tests for last-token vocabulary projection."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtk.qwen_forward import last_token_logits


class Backbone(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(128, 64)

    def __call__(self, tokens, cache=None):
        return self.embed_tokens(tokens)


class MockQwen(nn.Module):

    def __init__(self, tied):
        super().__init__()

        self.args = SimpleNamespace(
            tie_word_embeddings=tied
        )

        self.model = Backbone()

        if not tied:
            self.lm_head = nn.Linear(
                64, 128, bias=False
            )

    def __call__(self, tokens, cache=None):

        hidden = self.model(tokens, cache=cache)

        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(
                hidden
            )

        return self.lm_head(hidden)


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("length", [1, 16, 128, 512])
@pytest.mark.parametrize("batch", [1, 2])
def test_last_token_projection(tied, length, batch):

    mx.random.seed(42)

    model = MockQwen(tied)

    tokens = mx.random.randint(
        0, 128, shape=(batch, length)
    )

    reference = model(tokens)[:, -1, :]

    optimized = last_token_logits(
        model, tokens
    )

    mx.eval(reference, optimized)

    assert optimized.shape == (batch, 128)

    np.testing.assert_allclose(
        np.array(reference),
        np.array(optimized),
        atol=1e-4,
        rtol=1e-4
    )
