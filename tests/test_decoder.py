"""Tests of the constrained decoder with fake LLMs."""

import json
from collections.abc import Callable
from typing import Any

import pytest

from src.caller import call_function
from src.decoder import ConstrainedDecoder
from src.models import FunctionDefinition, Schema

Script = Callable[[str], ConstrainedDecoder]

ALL_TYPES = FunctionDefinition.model_validate({
    "name": "fn_all",
    "parameters": {
        "text": {"type": "string"},
        "real": {"type": "number"},
        "whole": {"type": "integer"},
        "flag": {"type": "boolean"},
        "level": {"type": "string", "enum": ["low", "lower", "high"]},
        "list": {"type": "array", "items": {"type": "number"}},
        "nested": {"type": "object", "properties": {
            "tags": {"type": "array", "items": {"type": "string"}},
            "empty": {"type": "object"},
        }},
    },
})


def generate(decoder: ConstrainedDecoder, schema: dict[str, Any]) -> Any:
    """Generate one value on its own."""
    decoder.start("", "")
    decoder.value(Schema.model_validate(schema))
    return json.loads(decoder.text)


def test_noise_still_gives_valid_calls(
    random_decoder: ConstrainedDecoder,
) -> None:
    """The guarantee comes from the decoder, not from the LLM."""
    other = FunctionDefinition(name="fn_all_other")
    seen = set()
    for _ in range(60):
        call = call_function(random_decoder, [ALL_TYPES, other], 'say "hi"')
        seen.add(call.name)
        if call.name == "fn_all_other":
            assert call.parameters == {}
            continue
        values = call.parameters
        assert list(values) == list(ALL_TYPES.parameters)
        assert type(values["text"]) is str
        assert type(values["real"]) is float
        assert type(values["whole"]) is int
        assert type(values["flag"]) is bool
        assert values["level"] in ("low", "lower", "high")
        assert all(type(item) is float for item in values["list"])
        assert all(type(tag) is str for tag in values["nested"]["tags"])
        assert values["nested"]["empty"] == {}
        json.dumps(values, allow_nan=False)
    assert seen == {"fn_all", "fn_all_other"}


@pytest.mark.parametrize(("script", "expected"), [
    ("2}", 2.0), ("-7.25,", -7.25), ("1000000}", 1e6), ("5e-3}", 0.005),
    ("0.5}", 0.5),
])
def test_number(scripted: Script, script: str, expected: float) -> None:
    """Numbers are always floats, even when the LLM writes "2"."""
    value = generate(scripted(script), {"type": "number"})
    assert type(value) is float
    assert value == expected


def test_integer(scripted: Script) -> None:
    """An integer stays an integer, even a huge one."""
    huge = 123456789012345678901234567890
    assert generate(scripted(f"{huge}}}"), {"type": "integer"}) == huge
    assert type(generate(scripted("4.5}"), {"type": "integer"})) is int


@pytest.mark.parametrize(("script", "expected"), [
    ('"hello"}', "hello"), ('""}', ""), ('"end."}', "end."),
    (r'"say \"hi\""', 'say "hi"'), (r'"\\d+"', r"\d+"), ('"ação"', "ação"),
])
def test_string(scripted: Script, script: str, expected: str) -> None:
    """Quotes, backslashes and accents survive."""
    assert generate(scripted(script), {"type": "string"}) == expected


def test_choice_with_common_prefix(scripted: Script) -> None:
    """A name can be the beginning of another one."""
    names = ["fn_add", "fn_add_numbers", "fn_greet"]
    for name in names:
        decoder = scripted(f' "{name}",')
        decoder.start("", "")
        assert decoder.choose(names) == name


def test_array(scripted: Script) -> None:
    """The LLM decides how many items there are."""
    schema = {"type": "array", "items": {"type": "integer"}}
    assert generate(scripted(" [1, 22, 3]}"), schema) == [1, 22, 3]
    assert generate(scripted(" []}"), schema) == []


def test_endless_values_are_closed(scripted: Script) -> None:
    """An LLM stuck in a loop cannot block the program."""
    text = generate(scripted('"' + "a" * 5000), {"type": "string"})
    assert set(text) == {"a"}
    assert type(generate(scripted("9" * 5000), {"type": "number"})) is float
    endless = generate(
        scripted(" [" + "1, " * 5000),
        {"type": "array", "items": {"type": "integer"}},
    )
    assert set(endless) == {1}
