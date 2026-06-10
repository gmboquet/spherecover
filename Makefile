# Developer convenience targets for spherecover.
# Everything runs inside a local virtualenv at ./.venv so nothing leaks in from
# the system Python -- `make venv` builds it, the rest reuse it.

VENV    := .venv
PYTHON  := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip

.DEFAULT_GOAL := help
.PHONY: help venv install install-core test test-core lint format cov clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## Create the local virtualenv
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

install: venv  ## Install the package with the full dev toolchain
	$(PIP) install -e ".[dev]"

install-core: venv  ## Install ONLY the numpy core (+ pytest) to mirror the core-only CI job
	$(PIP) install numpy pytest
	$(PIP) install -e . --no-deps

test: ## Run the full test suite
	$(PYTHON) -m pytest

test-core: ## Run the suite against the numpy-only install (optional-dep tests skip)
	$(PYTHON) -m pytest -rs

cov: ## Run tests with a coverage report
	$(PYTHON) -m pytest --cov=spherecover --cov-report=term-missing

lint: ## Lint with ruff
	$(PYTHON) -m ruff check src tests

format: ## Auto-format with ruff
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

clean: ## Remove build/test caches and the venv
	rm -rf $(VENV) build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
