"""Entry point: python -m src [options]."""

import argparse
import sys
import time

from src.caller import call_function
from src.decoder import ConstrainedDecoder
from src.files import load_functions, load_prompts, save_calls, warn
from src.models import FunctionCall
from src.tokenizer import Tokenizer


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural language requests into function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="JSON file describing the available functions",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="JSON file containing the requests",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json",
        help="where to write the function calls",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="Hugging Face name of the LLM (default: %(default)s)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="show every decision taken by the LLM",
    )
    return parser.parse_args()


def load_decoder(model_name: str, trace: bool) -> ConstrainedDecoder:
    """Load the LLM and connect it to a decoder."""
    # Importing the SDK takes several seconds. Doing it here lets a mistake in
    # the input files be reported immediately.
    from llm_sdk import Small_LLM_Model

    try:
        llm = Small_LLM_Model(model_name)
    except (ImportError, ValueError, RuntimeError) as error:
        # On NVIDIA machines the SDK needs a package it does not install, and
        # the GPU may also lack memory. The CPU is slower but always there.
        warn(f"default device not usable, trying the CPU ({error})")
        llm = Small_LLM_Model(model_name, device="cpu")
    tokenizer = Tokenizer.from_files(
        llm.get_path_to_vocab_file(), llm.get_path_to_merges_file()
    )
    return ConstrainedDecoder(
        logits=llm.get_logits_from_input_ids, tokenizer=tokenizer, trace=trace
    )


def run(args: argparse.Namespace) -> None:
    """Process every request and save the results."""
    functions = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)
    # Writing an empty result now reveals a bad output path before the long
    # part of the work, not after it.
    save_calls(args.output, [])
    print(f"{len(functions)} functions, {len(prompts)} requests")

    calls: list[FunctionCall] = []
    if prompts:
        print(f"Loading {args.model}...")
        decoder = load_decoder(args.model, args.trace)
        start = time.perf_counter()
        for index, prompt in enumerate(prompts, 1):
            print(f"[{index}/{len(prompts)}] {prompt!r}")
            try:
                call = call_function(decoder, functions, prompt)
            except (ValueError, RuntimeError) as error:
                warn(f"request skipped: {error}")
                continue
            print(f"    {call.name}({call.parameters})")
            calls.append(call)
        print(f"Done in {time.perf_counter() - start:.1f}s")
    save_calls(args.output, calls)
    print(f"{len(calls)} function calls written to {args.output}")


def main() -> int:
    """Run the program and turn failures into a message and an exit code."""
    args = parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        # Last resort: whatever happens in the SDK (no network, unknown
        # model...), the user gets a message instead of a traceback.
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
