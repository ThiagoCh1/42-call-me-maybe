"""A small byte-level BPE tokenizer built from the model's own files.

The SDK already offers encode() and decode(), but constrained decoding needs
to know what every single token looks like anyway. Once the vocabulary is
loaded for that purpose, only the merge rules are missing to have a complete
tokenizer, so this module does the whole job.
"""

import json
import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, PrivateAttr

# Text is cut into word-like pieces before any merge happens, so a token never
# spans two words. This is the pattern published with Qwen, rewritten for the
# standard "re" module, which has no \p{L} (letter) or \p{N} (number) classes.
SPLIT_PATTERN = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:[^\r\n\w]|_)?[^\W\d_]+"
    r"|\d"
    r"| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def byte_symbols() -> list[str]:
    """Return the printable character that stands for each of the 256 bytes.

    Vocabulary files are JSON, where raw bytes such as a space or a newline
    would be awkward. GPT-2 introduced this table, and Qwen kept it: printable
    bytes represent themselves and the others are shifted above 255. That is
    where the famous "Ġ" (a space) comes from.
    """
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    symbols = []
    shift = 256
    for byte in range(256):
        if byte in printable:
            symbols.append(chr(byte))
        else:
            symbols.append(chr(shift))
            shift += 1
    return symbols


class Tokenizer(BaseModel):
    """Convert text to token ids and back.

    Attributes:
        vocab: Token (written with byte symbols) to token id.
        ranks: Pair of symbols to its priority. Lower means merged earlier.
    """

    vocab: dict[str, int]
    ranks: dict[tuple[str, str], int]
    _symbols: list[str] = PrivateAttr(default_factory=byte_symbols)
    _token_bytes: dict[int, bytes] = PrivateAttr(default_factory=dict)

    @classmethod
    def from_files(cls, vocab_path: str, merges_path: str) -> "Tokenizer":
        """Build the tokenizer from vocab.json and merges.txt."""
        with Path(vocab_path).open(encoding="utf-8") as file:
            vocab = json.load(file)
        ranks: dict[tuple[str, str], int] = {}
        with Path(merges_path).open(encoding="utf-8") as file:
            for line in file:
                pair = line.split()
                if len(pair) == 2:
                    ranks[(pair[0], pair[1])] = len(ranks)
        return cls(vocab=vocab, ranks=ranks)

    def model_post_init(self, _context: object) -> None:
        """Precompute the real bytes behind every token."""
        byte_of = {symbol: i for i, symbol in enumerate(self._symbols)}
        for token, token_id in self.vocab.items():
            # Special tokens such as <|im_end|> may use other characters.
            # They are never valid inside JSON, so they are left out.
            if all(char in byte_of for char in token):
                self._token_bytes[token_id] = bytes(
                    byte_of[char] for char in token
                )

    @property
    def token_bytes(self) -> dict[int, bytes]:
        """Token id to the bytes it adds to the text."""
        return self._token_bytes

    def _merge(self, piece: str) -> list[str]:
        """Apply the BPE merges to one piece of text.

        We start from single bytes and keep joining the neighbouring pair with
        the best rank, which replays the order learned during the tokenizer's
        training. It stops when no neighbouring pair is known.
        """
        parts = [self._symbols[byte] for byte in piece.encode()]
        while len(parts) > 1:
            pairs = list(zip(parts, parts[1:]))
            best = min(pairs, key=lambda p: self.ranks.get(p, len(self.ranks)))
            if best not in self.ranks:
                break
            merged: list[str] = []
            i = 0
            while i < len(parts):
                if tuple(parts[i:i + 2]) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return parts

    def encode(self, text: str) -> list[int]:
        """Turn text into token ids."""
        ids: list[int] = []
        for piece in SPLIT_PATTERN.findall(unicodedata.normalize("NFC", text)):
            ids.extend(self.vocab[part] for part in self._merge(piece))
        return ids

    def decode_bytes(self, ids: list[int]) -> bytes:
        """Return the raw bytes behind token ids."""
        return b"".join(self._token_bytes.get(i, b"") for i in ids)

    def decode(self, ids: list[int]) -> str:
        """Turn token ids back into text.

        A character such as an emoji can be split across several tokens, which
        is why the bytes are joined first and only then read as UTF-8.
        """
        return self.decode_bytes(ids).decode("utf-8", errors="replace")
