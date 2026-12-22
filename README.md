*This project has been created as part of the 42 curriculum by thribeir.*

# call me maybe

## Description

Large language models are good at understanding requests, but bad at answering
in a format a program can use. This project closes that gap: it reads requests
in natural language and translates each one into a **function call**, with the
name of the function and correctly typed arguments.

```text
"What is the sum of 2 and 3?"  ->  fn_add_numbers(a=2.0, b=3.0)
```

The program never answers the question itself. It says which function would.

The interesting part is the size of the model. Qwen3-0.6B is tiny and breaks
JSON often when it writes freely. Here it cannot: the program controls which
tokens are available at each step (**constrained decoding**), so the output is
valid JSON and respects the function's schema whatever the model prefers.

## Instructions

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
make install     # uv sync
make run         # uv run python -m src
```

The first run downloads the model (about 1.5 GB). Dependencies take a few GB
too, because the provided SDK relies on PyTorch.

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` |
| `--model` | `Qwen/Qwen3-0.6B` |
| `--trace` | off, shows every decision of the model |

Other rules: `make debug` (pdb), `make test`, `make lint`, `make lint-strict`
and `make clean`. Options go through `ARGS`, as in `make run ARGS="--trace"`.

## Example Usage

```bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  }
]
```

With `--trace`, each line is one question asked to the model: how many tokens
were allowed, which one it chose and, if it wanted something forbidden, what
was blocked.

```text
[1/1] 'Is -17 even?'
        11 allowed -> '_is'
        13 allowed -> ' -'
        10 allowed -> '1'
       316 allowed -> '7'
       316 allowed -> '}}\n'
    fn_is_even({'n': -17})
```

## Algorithm Explanation

An LLM writes one token at a time. For each step it gives a score (logit) to
every token of its vocabulary, about 150 000 of them. Constrained decoding
steps in at that moment:

1. ask the model for the logits;
2. find which tokens keep the document valid;
3. set the logits of all the others to minus infinity;
4. take the best remaining token, and repeat.

**The structure follows the schema.** The document always has the shape
`{"name": ..., "parameters": {...}}`. Braces, keys and commas are not choices,
so the decoder writes them itself. The model is only asked about values, and
there is one method per type in `src/decoder.py`:

- **Function name, boolean, enum** (`choose`): all the options are tokenized,
  and only tokens that continue one of them are allowed. It works like
  autocomplete: once a single option is left, the rest is known.
- **Number** (`number`): a token is allowed if the text plus this token is
  still the beginning of a number. The model can stop only when the number is
  complete. A `number` without a decimal part receives `.0`.
- **String** (`string`): any text is allowed except what would break JSON (a
  raw line break, an invalid escape). A quote ends the string.
- **Array and object** (`array`, `object`): they call `value` again for their
  content, so nesting needs no special case. After each item of an array, the
  model chooses between a comma and a closing bracket.

**From tokens to text.** `vocab.json` gives the text of each token, written
with one symbol per byte (`Ġ` is a space). `src/tokenizer.py` turns it into
real bytes, and regular expressions then classify the whole vocabulary once.
The result is a numpy array of booleans that is reused at each step.

```text
request -> prompt.py -> tokenizer.py -> LLM -> logits -> decoder.py -> JSON
                                         ^                   |
                                         +---- next token ---+
```

## Design Decisions

- **The LLM chooses the function**, never a keyword search. It sees the list of
  signatures and descriptions, then picks a name among the valid ones.
- **Greedy decoding.** The best allowed token is always taken. There is no
  randomness, so the same input gives the same output on the same machine.
- **No call to the model without a real choice.** A call is by far the
  slowest operation, and most of a JSON document is punctuation and keys.
- **Own tokenizer.** Masks require reading the vocabulary anyway, and with the
  merge rules BPE is about 30 more lines. `encode` and `decode` from the SDK
  are not used. Both gave the same ids in every comparison made.
- **The decoder only knows a function** that turns ids into logits. Tests can
  replace the model with a fake one and run in a second.
- **pydantic for every class**, both to validate input files and to check the
  final call.
- **Partial failures are survivable.** An invalid entry is skipped with a
  warning, and an unusable GPU falls back to the CPU. An unreadable file stops
  the program with a clear message.
- **Always a function.** The output format has no way to say "none of them", so
  an unrelated request gets the closest function.

`torch` and `transformers` are dependencies of the provided `llm_sdk`. The code
in `src/` does not import them.

## Performance Analysis

Measured with Qwen3-0.6B. The first row is the provided file. The second adds
73 requests with other functions, many of them chosen to be difficult:
negative and huge numbers, Windows paths, quotes, accents, emojis, regular
expressions, enums, arrays and nested objects. The prompt was adjusted while
looking at part of them, so they are not a fully blind test.

| Requests | Function | Each argument | Whole call | Valid JSON |
|---|---|---|---|---|
| Provided (11) | 100% | 100% | 100% | 100% |
| All (84) | 99% | 93% | 88% | 100% |

- **Speed**: the 11 provided requests take about two minutes on a laptop CPU,
  model loading included (107 calls to the model).
- **Reliability**: the format does not depend on the model. A test replaces it
  with random scores and the output is still valid.
- **Where it fails**: mostly regular expressions that need reasoning (such as
  "all consonants"), and values the model prefers to normalise (`fr` when the
  request says "French"). Constraints guarantee the form, not the meaning.

## Challenges Faced

- **Tokens do not stop where JSON does.** At first the decoder wrote the opening
  quote and asked the model for the rest. Paths lost their first `/` and
  patterns their `[`. The reason: in ` "/home`, the space, the quote and the
  slash are a single token, so the model was facing a cut it had never seen.
  Generating the value together with its quote took my test set from 34 to 40
  correct calls out of 44.
- **Knowing when to stop.** The model often closes a string with `"}` or `",`,
  which are single tokens. Refusing them made strings too long. They are
  accepted, and only the part up to the quote is kept.
- **Names that start alike.** `fn_add` is also the beginning of
  `fn_add_numbers`. Options are compared with the comma that follows them.
- **Regular expressions inside JSON.** `\d` is an invalid escape and `\b` means
  backspace. Both are blocked, so the model has to write `\\d` or `\\b`.
- **Endless answers.** Small models can repeat themselves forever. Strings,
  numbers and arrays have a maximum length and are then closed properly.

## Testing Strategy

`make test` runs the suite in about a second, without downloading the model:

- a **random model** must always produce calls that respect the schema;
- a **scripted model** insists on a given text, to check numbers, escapes,
  accents, arrays, similar names and infinite loops;
- files that are missing, empty, malformed, not UTF-8 or with wrong types;
- the tokenizer, including characters split across tokens.

Accuracy and speed were measured separately with the real model.

## Bonus

- Tokenizer written from scratch, with public `encode` and `decode`.
- Nested arguments (arrays and objects) and enums.
- Other models of the Qwen family through `--model`, for example
  `Qwen/Qwen2.5-0.5B-Instruct`.
- Visualization of the generation with `--trace`.
- Fewer model calls and cached masks.
- Error recovery and test suite.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702), the
  paper behind constrained decoding with regular expressions
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909),
  the origin of BPE for language models
- [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE),
  Andrej Karpathy
- [JSON specification](https://www.json.org/) and
  [JSON Schema](https://json-schema.org/)
- [pydantic](https://docs.pydantic.dev/) and [uv](https://docs.astral.sh/uv/)

### AI usage

AI was used as a support tool for coding, testing and documentation. It helped
with:

- Implementing the constrained decoder, the BPE tokenizer and the handling of
  invalid input files.
- Finding edge cases, such as escaped quotes, negative numbers and names with a
  common prefix, and writing the tests for them.
- Measuring accuracy and speed with the real model.
- Meeting the flake8 and mypy requirements.
- Writing the documentation.

Note: the overall architecture and the core logic are my own design: the steps
from request to JSON, the data models, the blocking of invalid tokens and the
way the function name is chosen.
