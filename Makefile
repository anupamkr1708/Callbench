# CallBench P01. Run inside an activated virtualenv. No project target uses sudo.
PY ?= python
export OMP_NUM_THREADS ?= 1
export OPENBLAS_NUM_THREADS ?= 1
export MKL_NUM_THREADS ?= 1

.PHONY: setup doctor test-fast lint typecheck schemas demo-core lock-check

PYTAG := $(shell $(PY) -c 'import sys; print("%d%d" % sys.version_info[:2])')
LOCK  := locks/constraints-py$(PYTAG).txt

setup:
	@echo "Installing project + dev dependencies (needs network ONCE; runtime afterwards is offline)"
	@if [ -f "$(LOCK)" ]; then \
	  echo "Using tested lock $(LOCK)"; \
	  $(PY) -m pip install -c "$(LOCK)" -e ".[dev]"; \
	else \
	  echo "WARNING: no tested lock for Python $(PYTAG); installing unpinned (tested: 3.10, 3.11, 3.12, 3.13 suite runs)"; \
	  $(PY) -m pip install -e ".[dev]"; \
	fi

doctor:
	$(PY) -m callbench doctor

test-fast:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

typecheck:
	$(PY) -m mypy

schemas:
	$(PY) scripts/export_schemas.py

demo-core:
	$(PY) -m callbench demo-core

p02-verify:
	python -m ruff check src tests scripts
	python -m ruff format --check src tests scripts
	python -m mypy
	python -m pytest tests/p02
	python -m callbench matrix --dataset datasets/contract2
