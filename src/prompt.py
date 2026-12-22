"""Text given to the LLM before it starts writing the function call."""

import json

from src.models import FunctionDefinition, Schema


def describe_type(schema: Schema) -> str:
    """Write a type in a compact way, close to a Python annotation."""
    if schema.enum is not None:
        return " | ".join(json.dumps(option) for option in schema.enum)
    if schema.type == "array" and schema.items is not None:
        return f"array of {describe_type(schema.items)}"
    if schema.type == "object":
        fields = ", ".join(
            f"{name}: {describe_type(field)}"
            for name, field in schema.properties.items()
        )
        return f"{{{fields}}}"
    return schema.type


def describe_function(function: FunctionDefinition) -> str:
    """Write the signature of a function followed by its description."""
    parameters = ", ".join(
        f"{name}: {describe_type(schema)}"
        for name, schema in function.parameters.items()
    )
    lines = [f"{function.name}({parameters}): {function.description}"]
    for name, schema in function.parameters.items():
        if schema.description:
            lines.append(f"  {name}: {schema.description}")
    return "\n".join(lines)


# The model knows regular expressions, but without a reminder it tends to write
# the word "digit" where a pattern is expected.
REGEX_REMINDER = (
    'Examples of regex: "[A-Z]" for capital letters, "[0-9]" for digits, '
    '"tree" for the word tree.'
)


def build_prompt(functions: list[FunctionDefinition], request: str) -> str:
    """Present the functions and the request, and stop where JSON begins."""
    listing = "\n".join(describe_function(function) for function in functions)
    return (
        "Available functions:\n"
        f"{listing}\n\n"
        f"{REGEX_REMINDER}\n\n"
        "Translate the user request into a JSON function call. "
        "Copy the argument values exactly as they appear in the request.\n\n"
        f"User request: {request}\n"
        "Function call:"
    )
