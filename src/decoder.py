"""Constrained decoding: the LLM writes JSON, but only the JSON we allow.

At every step the model gives a score (logit) to each token of its vocabulary.
Before picking the best one, every token that would break the expected
structure has its score replaced by minus infinity. The model still makes all
the meaningful decisions, but an invalid answer is simply out of its reach.

The structure comes from the schema, and the code follows its shape: there is
one method per JSON type, and arrays and objects call value() again for what
they contain. Punctuation and keys are not decisions, so they are written
directly, without spending a (slow) call to the model on them.

One detail matters a lot for the quality of the answers: tokens do not stop
where JSON does. In '"path": "/home', the space, the quote and the slash are a
single token. If we wrote ' "' ourselves and then asked for the rest, the model
would face a cut it never saw in training, and it tends to drop the slash. This
is why each value is generated together with the space and quote before it.
"""

import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, PrivateAttr

from src.models import Schema
from src.tokenizer import Tokenizer

Mask = npt.NDArray[np.bool_]

# What may appear between the quotes of a JSON string. Escapes must be complete
# inside a single token, so we never have to remember a pending backslash.
# \b and \f are legal JSON, but here they would nearly always be a regex "\b"
# that the model forgot to escape, so it is pushed towards "\\b" instead.
CONTENT = r'(?:[^"\\\x00-\x1f]|\\["\\/nrt])*'
# Many tokens glue the closing quote to what follows it, such as '"}' or '",'.
# Refusing them would hide the model's intention to stop, so they are accepted
# as "close the string here" and only the part up to the quote is kept.
CLOSING = r'"[\s,\]}]*'
STRING_START = re.compile(rf' ?"{CONTENT}')
STRING_START_AND_END = re.compile(rf'( ?"{CONTENT}){CLOSING}')
STRING_MIDDLE = re.compile(CONTENT)
STRING_END = re.compile(rf"({CONTENT}){CLOSING}")

NUMBER_CHARS = re.compile(r" ?[-+.eE0-9]*")
INTEGER = re.compile(r" ?-?(0|[1-9]\d*)")
INTEGER_PREFIX = re.compile(r" ?-?(0|[1-9]\d*)?")
# The exponent is limited to two digits to stay within the range of a float.
NUMBER = re.compile(r" ?-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d{1,2})?")
NUMBER_PREFIX = re.compile(
    r" ?-?((0|[1-9]\d*)(\.\d*|(\.\d+)?[eE][+-]?\d{0,2})?)?"
)
NUMBER_END = re.compile(r"\s*[,\]}\n][\s,\]}]*")

ARRAY_END = re.compile(r"\s*\][\s,\]}]*")
ARRAY_NEXT = re.compile(r'\s*,[\s"{\[]*')
# How a first item can start, for each type.
ARRAY_FIRST = {
    "string": STRING_START,
    "number": re.compile(r" ?[-0-9]+"),
    "integer": re.compile(r" ?[-0-9]+"),
    "boolean": re.compile(r" ?(true|false)"),
    "array": re.compile(r'\s*\[[\s"{\[\]]*'),
    "object": re.compile(r'\s*\{[\s"}]*'),
}

# A small model sometimes falls into a loop. These limits guarantee that every
# value ends, and since we decide how it ends, the JSON remains valid.
MAX_NUMBER_LENGTH = 64
MAX_ARRAY_ITEMS = 32
MIN_STRING_TOKENS = 64


class ConstrainedDecoder(BaseModel):
    """Write a JSON document token by token under the control of a schema.

    Attributes:
        logits: Function returning the score of every token, given the ids
            written so far. The decoder knows nothing else about the LLM,
            which also makes it easy to test with a fake one.
        tokenizer: Tokenizer matching the LLM.
        trace: Print each decision of the model.
    """

    logits: Callable[[list[int]], list[float]]
    tokenizer: Tokenizer
    trace: bool = False
    _context: list[int] = PrivateAttr(default_factory=list)
    _text: str = PrivateAttr(default="")
    _string_limit: int = PrivateAttr(default=MIN_STRING_TOKENS)
    _tokens: dict[int, str] = PrivateAttr(default_factory=dict)
    _masks: dict[re.Pattern[str], Mask] = PrivateAttr(default_factory=dict)

    def model_post_init(self, _context: object) -> None:
        """Prepare a text version of the vocabulary for the patterns."""
        # latin-1 maps each byte to exactly one character. Tokens holding half
        # of an emoji are therefore not a problem for the regular expressions.
        self._tokens = {
            token_id: data.decode("latin-1")
            for token_id, data in self.tokenizer.token_bytes.items()
        }

    @property
    def text(self) -> str:
        """The JSON written so far."""
        return self._text

    def start(self, context: str, request: str) -> None:
        """Begin a new document.

        Args:
            context: Everything the model reads before writing.
            request: The user's request. No argument should be much longer
                than it, so it is used to limit the length of the strings.
        """
        self._context = self.tokenizer.encode(context)
        self._text = ""
        self._string_limit = max(
            MIN_STRING_TOKENS, 2 * len(self.tokenizer.encode(request))
        )

    def write(self, text: str) -> None:
        """Append text to the document, without asking anything."""
        self._text += text

    def _mask(self, pattern: re.Pattern[str]) -> Mask:
        """Return which tokens fully match a pattern.

        Going through 150 000 tokens is slow in Python, but the answer never
        changes, so it is computed once per pattern and then reused.
        """
        if pattern not in self._masks:
            mask = np.zeros(max(self._tokens) + 1, dtype=np.bool_)
            for token_id, token in self._tokens.items():
                mask[token_id] = pattern.fullmatch(token) is not None
            self._masks[pattern] = mask
        return self._masks[pattern]

    def _pick(self, allowed: Mask, written: list[int]) -> int:
        """Ask the model for its favourite token among the allowed ones.

        Args:
            allowed: One boolean per token of the vocabulary.
            written: Tokens of the value being generated, which is not part of
                the document yet.
        """
        # The finished part is tokenized again from its text, so the model
        # always reads it cut in the usual way, whoever wrote each piece.
        ids = self._context + self.tokenizer.encode(self._text) + written
        # The model may score more ids than the vocabulary has tokens (padding
        # and special tokens). None of them belongs in a JSON document.
        scores = np.array(self.logits(ids))[:len(allowed)]
        masked = np.where(allowed[:len(scores)], scores, -np.inf)
        best = int(masked.argmax())
        if self.trace:
            self._show(best, int(scores.argmax()), int(allowed.sum()))
        return best

    def _show(self, best: int, wanted: int, count: int) -> None:
        """Print one decision, and what the model wanted if it was refused."""
        line = f"    {count:>6} allowed -> {self.tokenizer.decode([best])!r}"
        if wanted != best:
            line += f"  (blocked {self.tokenizer.decode([wanted])!r})"
        print(line)

    def value(self, schema: Schema, lead: str = " ") -> None:
        """Write one value of the requested type.

        Args:
            schema: Type of the value.
            lead: Space between the value and the text before it.
        """
        if schema.enum is not None:
            options = schema.enum
            if schema.type == "number":
                options = [float(option) for option in options]
            self.choose(options, lead)
        elif schema.type == "string":
            self.string(lead)
        elif schema.type in ("number", "integer"):
            self.number(lead, schema.type == "integer")
        elif schema.type == "boolean":
            self.choose([True, False], lead)
        elif schema.type == "array" and schema.items is not None:
            self.array(schema.items, lead)
        else:
            self.object(schema.properties, lead)

    def choose(self, options: list[Any], lead: str = " ") -> Any:
        """Let the model pick one value out of a closed list.

        All the options are tokenized, and at each step only the tokens that
        continue at least one of them are allowed. As soon as a single option
        is left there is nothing more to ask.

        The comma put after each option marks its end. Without it, "fn_add"
        would be indistinguishable from the start of "fn_add_numbers".
        """
        by_text = {
            json.dumps(option, ensure_ascii=False): option
            for option in options
        }
        paths = {
            text: self.tokenizer.encode(f"{lead}{text},") for text in by_text
        }
        written: list[int] = []
        while len(paths) > 1:
            following = {path[len(written)] for path in paths.values()}
            if len(following) == 1:
                token_id = following.pop()
            else:
                allowed = np.zeros(max(self._tokens) + 1, dtype=np.bool_)
                allowed[list(following)] = True
                token_id = self._pick(allowed, written)
            written.append(token_id)
            paths = {
                text: path for text, path in paths.items()
                if path[:len(written)] == written
            }
        text = next(iter(paths))
        self.write(lead + text)
        return by_text[text]

    def string(self, lead: str = " ") -> None:
        """Write a string: free text until the model closes the quote."""
        written: list[int] = []
        inside, end = STRING_START, STRING_START_AND_END
        while len(written) < self._string_limit:
            allowed = self._mask(inside) | self._mask(end)
            token_id = self._pick(allowed, written)
            closing = end.fullmatch(self._tokens[token_id])
            if closing:
                last = closing.group(1).encode("latin-1")
                break
            written.append(token_id)
            inside, end = STRING_MIDDLE, STRING_END
        else:
            last = b""
        data = self.tokenizer.decode_bytes(written) + last
        text = data.decode("utf-8", errors="replace")
        self.write(lead + text.lstrip(" ") + '"')

    def number(self, lead: str = " ", integer: bool = False) -> None:
        """Write a number, always with a decimal part unless it is an integer.

        A token is valid if the number, once extended with it, can still become
        a correct one: "-", "3" and "3." are good starts, "3.1.4" is not. The
        model may stop only when what it has written is already a number.
        """
        prefix = INTEGER_PREFIX if integer else NUMBER_PREFIX
        complete = INTEGER if integer else NUMBER
        numeric = np.flatnonzero(self._mask(NUMBER_CHARS)).tolist()
        end = self._mask(NUMBER_END)
        number = ""
        written: list[int] = []
        while len(number) < MAX_NUMBER_LENGTH:
            allowed = np.zeros_like(end)
            for token_id in numeric:
                if prefix.fullmatch(number + self._tokens[token_id]):
                    allowed[token_id] = True
            if complete.fullmatch(number):
                allowed |= end
            token_id = self._pick(allowed, written)
            if end[token_id]:
                break
            number += self._tokens[token_id]
            written.append(token_id)
        if not complete.fullmatch(number):
            # Only possible when the length limit cut it, as in "1." or "1e".
            number += "0"
        elif not integer and not re.search(r"[.eE]", number):
            number += ".0"
        self.write(lead + number.lstrip(" "))

    def array(self, items: Schema, lead: str = " ") -> None:
        """Write an array, asking the model after each item if it goes on."""
        self.write(lead + "[")
        end = self._mask(ARRAY_END)
        for count in range(MAX_ARRAY_ITEMS):
            go_on = ARRAY_NEXT if count else ARRAY_FIRST[items.type]
            if end[self._pick(end | self._mask(go_on), [])]:
                break
            if count:
                self.write(",")
            self.value(items, " " if count else "")
        self.write("]")

    def object(self, properties: dict[str, Schema], lead: str = " ") -> None:
        """Write an object: the keys are imposed, only values are generated."""
        self.write(lead + "{")
        for position, (key, schema) in enumerate(properties.items()):
            separator = ", " if position else ""
            self.write(f"{separator}{json.dumps(key, ensure_ascii=False)}:")
            self.value(schema)
        self.write("}")
