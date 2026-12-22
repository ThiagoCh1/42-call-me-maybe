"""Tests of the input and output files, including the broken ones."""

import json
from pathlib import Path

import pytest

from src.files import load_functions, load_list, load_prompts, save_calls
from src.models import FunctionCall, Schema


@pytest.mark.parametrize(("content", "message"), [
    (b"", "invalid JSON"),
    (b'[{"prompt": "a",}]', "invalid JSON"),
    (b'{"prompt": "a"}', "JSON array"),
    (b"\xff\xfe\x00", "UTF-8"),
    (b"[" * 200_000, "nested|invalid"),
])
def test_bad_files(tmp_path: Path, content: bytes, message: str) -> None:
    """Each problem has its own message."""
    path = tmp_path / "input.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        load_list(str(path))


def test_missing_file_and_directory(tmp_path: Path) -> None:
    """Paths that are not files are reported."""
    with pytest.raises(ValueError, match="not found"):
        load_list(str(tmp_path / "nothing.json"))
    with pytest.raises(ValueError, match="cannot read"):
        load_list(str(tmp_path))


def test_bad_entries_are_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Valid entries are kept when others are broken."""
    path = tmp_path / "prompts.json"
    path.write_text('[{"prompt": "ok"}, {"text": "x"}, 3, {"prompt": 4}]')
    assert load_prompts(str(path)) == ["ok"]
    assert capsys.readouterr().err.count("Warning:") == 3


def test_function_definitions(tmp_path: Path) -> None:
    """Aliases are accepted, unknown types and duplicates are not."""
    path = tmp_path / "functions.json"
    path.write_text(json.dumps([
        {"name": "a", "parameters": {"x": {"type": "float"}}},
        {"name": "a", "parameters": {}},
        {"name": "b", "parameters": {"x": {"type": "banana"}}},
        {"name": "c", "parameters": {"x": {"type": "array"}}},
    ]))
    functions = load_functions(str(path))
    assert [function.name for function in functions] == ["a"]
    assert functions[0].parameters["x"].type == "number"
    path.write_text("[]")
    with pytest.raises(ValueError, match="no usable function"):
        load_functions(str(path))


def test_enum_must_match_type() -> None:
    """A boolean is not an integer, whatever Python thinks."""
    with pytest.raises(ValueError):
        Schema.model_validate({"type": "integer", "enum": [1, True]})


def test_save(tmp_path: Path) -> None:
    """Directories are created and the content can be read back."""
    path = tmp_path / "new" / "calls.json"
    call = FunctionCall(prompt="olá", name="f", parameters={"a": 2.0})
    save_calls(str(path), [call])
    assert '"a": 2.0' in path.read_text(encoding="utf-8")
    assert load_list(str(path)) == [call.model_dump()]
    with pytest.raises(ValueError, match="cannot write"):
        save_calls(str(tmp_path), [])
