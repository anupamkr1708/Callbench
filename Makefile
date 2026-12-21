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

.PHONY: fetch-models verify-assets smoke-audio
MODEL_ROOT ?= $(CB_HOME)/models

fetch-models:
	@test -n "$(CB_HOME)"
	$(PY) -m callbench speech fetch-models --model-root "$(MODEL_ROOT)" --lock "$(MODEL_ROOT)/models.lock.json"

verify-assets:
	@test -n "$(CB_HOME)" && test -n "$(RUN_ID)"
	$(PY) -m callbench speech verify-models --model-root "$(MODEL_ROOT)" --lock "$(MODEL_ROOT)/models.lock.json"
	$(PY) -m callbench speech verify-assets --run-id "$(RUN_ID)"

smoke-audio:
	@test -n "$(CB_HOME)" && test -n "$(RUN_ID)"
	$(PY) -m callbench speech build --run-id "$(RUN_ID)" --spec datasets/speech/smoke.json
	$(PY) -m callbench speech verify-assets --run-id "$(RUN_ID)"
