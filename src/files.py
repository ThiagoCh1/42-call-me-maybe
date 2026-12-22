"""Reading the input files and writing the result.

Everything that can go wrong with a file ends up as a ValueError or an OSError
with a readable message. Only the entry point decides to stop the program.
"""

import json
import sys
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from src.models import FunctionCall, FunctionDefinition, PromptEntry

ModelT = TypeVar("ModelT", bound=BaseModel)


def warn(message: str) -> None:
    """Tell the user about a problem that does not stop the program."""
    print(f"Warning: {message}", file=sys.stderr)


def explain(error: ValidationError) -> str:
    """Summarise a pydantic error on one line."""
    return "; ".join(
        f"{'.'.join(map(str, item['loc'])) or 'entry'}: {item['msg']}"
        for item in error.errors()
    )


def load_list(path: str) -> list[Any]:
    """Load a JSON file that must contain an array."""
    try:
        # "utf-8-sig" also accepts files saved with a BOM by some editors.
        with Path(path).open(encoding="utf-8-sig") as file:
            data = json.load(file)
    except FileNotFoundError:
        raise ValueError(f"file not found: {path}") from None
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error.strerror}") from None
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not a UTF-8 text file") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from None
    except RecursionError:
        raise ValueError(f"{path} is nested too deeply") from None
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return data


def validate_entries(
    path: str, entries: list[Any], model: type[ModelT]
) -> list[ModelT]:
    """Validate each entry, leaving out the broken ones with a warning.

    One bad entry should not cost the user the results of all the others.
    """
    valid = []
    for index, entry in enumerate(entries):
        try:
            valid.append(model.model_validate(entry))
        except ValidationError as error:
            warn(f"entry {index} of {path} ignored: {explain(error)}")
    return valid


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load the functions the LLM can call. At least one is required."""
    functions: dict[str, FunctionDefinition] = {}
    for function in validate_entries(
        path, load_list(path), FunctionDefinition
    ):
        if function.name in functions:
            warn(f"function {function.name} is defined twice, keeping the "
                 "first definition")
        functions.setdefault(function.name, function)
    if not functions:
        raise ValueError(f"no usable function definition in {path}")
    return list(functions.values())


def load_prompts(path: str) -> list[str]:
    """Load the requests to process."""
    entries = validate_entries(path, load_list(path), PromptEntry)
    return [entry.prompt for entry in entries]


def save_calls(path: str, calls: list[FunctionCall]) -> None:
    """Write the function calls, creating the directory if needed."""
    output = Path(path)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as file:
            json.dump(
                [call.model_dump() for call in calls],
                file, indent=2, ensure_ascii=False, allow_nan=False,
            )
            file.write("\n")
    except OSError as error:
        raise ValueError(f"cannot write {path}: {error.strerror}") from None
