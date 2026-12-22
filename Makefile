MYPY_FLAGS = --warn-return-any --warn-unused-ignores \
	--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

test:
	uv run pytest

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

clean:
	find . -name .venv -prune -o -type d \( -name __pycache__ \
		-o -name .mypy_cache -o -name .pytest_cache \) \
		-exec rm -rf {} +

.PHONY: install run debug test lint lint-strict clean
