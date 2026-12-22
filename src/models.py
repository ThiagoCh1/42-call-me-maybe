"""Pydantic models describing the data that enters and leaves the program."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# People write types in different ways ("int", "float", "bool"...). They are
# folded into the JSON Schema names once, here, so that the decoder only has
# to know about one spelling of each type.
TYPE_ALIASES = {
    "int": "integer",
    "float": "number",
    "double": "number",
    "str": "string",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
}


class Schema(BaseModel):
    """The type of a value, following the JSON Schema vocabulary.

    The model refers to itself: an array describes its elements with another
    Schema, and an object does the same for each of its fields. This is what
    makes nested arguments possible without any special case.
    """

    type: Literal[
        "string", "number", "integer", "boolean", "array", "object"
    ]
    description: str = ""
    enum: list[Any] | None = Field(default=None, min_length=1)
    items: "Schema | None" = None
    properties: dict[str, "Schema"] = Field(default_factory=dict)

    @field_validator("type", mode="before")
    @classmethod
    def normalise_type(cls, value: Any) -> Any:
        """Accept common aliases such as "int" or "float"."""
        if isinstance(value, str):
            return TYPE_ALIASES.get(value.lower(), value.lower())
        return value

    @model_validator(mode="after")
    def check_consistency(self) -> "Schema":
        """Refuse schemas the decoder would not be able to honour."""
        if self.type == "array" and self.items is None:
            raise ValueError("an array needs an 'items' schema")
        if self.enum is None:
            return self
        expected: dict[str, tuple[type, ...]] = {
            "string": (str,),
            "integer": (int,),
            "number": (int, float),
            "boolean": (bool,),
        }
        for option in self.enum:
            # bool is a subclass of int in Python, hence the extra check.
            is_bool = isinstance(option, bool)
            if (not isinstance(option, expected.get(self.type, ()))
                    or is_bool != (self.type == "boolean")):
                raise ValueError(
                    f"enum value {option!r} is not a valid {self.type}"
                )
        return self


class FunctionDefinition(BaseModel):
    """A function the LLM is allowed to call."""

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Schema] = Field(default_factory=dict)
    returns: Schema | None = None


class PromptEntry(BaseModel):
    """One request written in natural language."""

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, Any]
