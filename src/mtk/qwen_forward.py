"""Last-token-only projection for pretrained Qwen."""


def last_token_logits(model, tokens, cache=None):

    hidden = model.model(
        tokens,
        cache=cache
    )

    hidden = hidden[:, -1:, :]

    if model.args.tie_word_embeddings:
        logits = model.model.embed_tokens.as_linear(
            hidden
        )
    else:
        logits = model.lm_head(hidden)

    return logits[:, -1, :]
