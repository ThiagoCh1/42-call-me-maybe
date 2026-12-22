"""Shared fixtures: a tiny tokenizer and fake LLMs, so no download needed."""

import random
from collections.abc import Callable

import pytest

from src.decoder import ConstrainedDecoder
from src.tokenizer import Tokenizer, byte_symbols

MERGES = [
    ("a", "d"), ("Ġ", '"'), ('"', "}"), ('"', ","), ("f", "n"), ("\\", "\\"),
    ("\\", '"'), ("\\", "b"), (".", '"'), ("]", "}"), ("t", "r"),
]


@pytest.fixture(scope="session")
def tokenizer() -> Tokenizer:
    """Provide a tokenizer with the 256 bytes and a few merged tokens."""
    tokens = byte_symbols() + [left + right for left, right in MERGES]
    return Tokenizer(
        vocab={token: i for i, token in enumerate(tokens)},
        ranks={pair: i for i, pair in enumerate(MERGES)},
    )


@pytest.fixture
def random_decoder(tokenizer: Tokenizer) -> ConstrainedDecoder:
    """Provide a decoder whose LLM is pure noise."""
    noise = random.Random(42)
    # A few more scores than tokens, as with the real model.
    size = len(tokenizer.vocab) + 10
    return ConstrainedDecoder(
        logits=lambda ids: [noise.gauss(0, 1) for _ in range(size)],
        tokenizer=tokenizer,
    )


@pytest.fixture
def scripted(tokenizer: Tokenizer) -> Callable[[str], ConstrainedDecoder]:
    """Provide decoders whose LLM insists on writing a given text."""
    texts = [tokenizer.token_bytes[i] for i in range(len(tokenizer.vocab))]

    def build(script: str) -> ConstrainedDecoder:
        target = script.encode()

        def logits(ids: list[int]) -> list[float]:
            # Prefer whichever token continues the script, longest first.
            written = b"".join(texts[i] for i in ids)
            rest = target.removeprefix(written)
            return [
                float(len(text)) if rest.startswith(text) else -1.0
                for text in texts
            ]

        return ConstrainedDecoder(logits=logits, tokenizer=tokenizer)

    return build
