"""Turn one request into one function call."""

import json

from src.decoder import ConstrainedDecoder
from src.models import FunctionCall, FunctionDefinition, Schema
from src.prompt import build_prompt


def call_function(
    decoder: ConstrainedDecoder,
    functions: list[FunctionDefinition],
    request: str,
) -> FunctionCall:
    """Generate the function call that answers a request.

    Args:
        decoder: Decoder connected to the LLM.
        functions: Functions the LLM can choose from.
        request: Request in natural language.

    Returns:
        The validated call.
    """
    decoder.start(build_prompt(functions, request), request)
    decoder.write(' {"name":')
    name = decoder.choose([function.name for function in functions])
    chosen = next(f for f in functions if f.name == name)
    decoder.write(', "parameters":')
    decoder.value(Schema(type="object", properties=chosen.parameters))
    decoder.write("}")
    return FunctionCall(prompt=request, **json.loads(decoder.text))
