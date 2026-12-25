RUFF ?= ruff
PYTHON ?= python3
SOURCES := impolicyhub tests

.PHONY: check-lint auto-format test test-policies

check-lint:
	$(RUFF) check $(SOURCES)
	$(RUFF) format --check $(SOURCES)

auto-format:
	$(RUFF) check --fix-only --no-unsafe-fixes $(SOURCES)
	$(RUFF) format $(SOURCES)

test:
	$(PYTHON) -m pytest -q -rs tests/core

test-policies:
	$(PYTHON) -m pytest -q -rs tests/policies
