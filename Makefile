.PHONY: install check lint format test sandbox-up sandbox-down hooks

install:            ## dev tools only (runs anywhere, no GPU, no Docker)
	uv sync --extra dev --extra chem

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -q

check: lint
	uv run mypy
	uv run pytest -q

hooks:              ## run make check before every commit
	printf '#!/bin/sh\nmake check\n' > .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit

sandbox-up:         ## start the isolated stack (see sandbox/README.md)
	docker compose -f sandbox/compose.yaml up -d --build

sandbox-down:
	docker compose -f sandbox/compose.yaml down -v

notebook:           ## regenerate the Kaggle notebook from src/agentsec
	uv run python scripts/build_kaggle_notebook.py
