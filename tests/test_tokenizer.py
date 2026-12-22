"""Tests of the BPE tokenizer."""

import pytest

from src.tokenizer import Tokenizer


@pytest.mark.parametrize("text", [
    "", " ", "hello world", "a  b\t\n\n c ", "São Paulo 東京 🎉",
    '{"a": [1.5]}', "x_y __init__ C:\\dir", "don't WE'LL", "1²½ ٣",
])
def test_round_trip(tokenizer: Tokenizer, text: str) -> None:
    """Decoding the encoded text gives the text back."""
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_merges_are_applied(tokenizer: Tokenizer) -> None:
    """Known pairs become one token."""
    assert tokenizer.encode("add") == [
        tokenizer.vocab["ad"], tokenizer.vocab["d"]
    ]
    assert tokenizer.encode(' "') == [tokenizer.vocab['Ġ"']]


def test_character_split_across_tokens(tokenizer: Tokenizer) -> None:
    """An emoji is 4 bytes, hence 4 tokens in this small vocabulary."""
    ids = tokenizer.encode("🎉")
    assert len(ids) == 4
    assert tokenizer.decode(ids) == "🎉"
    assert tokenizer.decode(ids[:2]) == "\ufffd"
