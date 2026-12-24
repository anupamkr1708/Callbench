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

# ---- P04: model-backed replay. Only build-llama and fetch-planner use the network. ----
.PHONY: build-llama fetch-planner verify-planner smoke-agent test-integration
LLAMA_DIR ?= $(HOME)/callbench-work/llama.cpp
LLAMA_SERVER ?= $(LLAMA_DIR)/build/bin/llama-server
PLANNER_ROOT ?= $(CB_HOME)/planner
ASR_ROOT ?= $(HOME)/callbench-evidence/p03-review/models
ASR_LOCK ?= $(ASR_ROOT)/models.lock.json
RUN_ID ?= smoke-agent
VOICE ?= en-us
SPEED ?= 175

build-llama:
	bash scripts/build_llama.sh "$(LLAMA_DIR)"

fetch-planner:
	@test -n "$(CB_HOME)" && test -n "$(REVISION)"
	$(PY) -m callbench agent fetch-model --model-root "$(PLANNER_ROOT)" --revision "$(REVISION)"

verify-planner:
	@test -n "$(CB_HOME)"
	$(PY) -m callbench agent verify-model --model-root "$(PLANNER_ROOT)"

smoke-agent:
	@test -n "$(CB_HOME)"
	$(PY) -m callbench agent replay --run-id "$(RUN_ID)" --llama-server "$(LLAMA_SERVER)" \
	  --model-root "$(PLANNER_ROOT)" --asr-root "$(ASR_ROOT)" --asr-lock "$(ASR_LOCK)" \
	  --asr base.en --beam-size 1 --voice "$(VOICE)" --speed $(SPEED)

# Protocol test skips unless CB_PROTOCOL_GGUF is set (see docs/P04.md).
test-integration:
	CB_LLAMA_SERVER="$(LLAMA_SERVER)" $(PY) -m pytest tests/integration -rs

# ---- P05: paced playback, datasets and paired comparisons. Offline; see docs/P05.md ----
.PHONY: paced-trace benchmark-pilot report
SEED ?= 20261222
PILOT_ID ?=
EXP_ID ?=
BASELINE ?= base.en
CANDIDATE ?= tiny.en
PLAYER ?=

paced-trace:
	@test -n "$(CB_HOME)" && test -n "$(EXP_ID)" || (echo "set CB_HOME and EXP_ID" && false)
	$(PY) -m callbench p05 paced-trace --exp-id "$(EXP_ID)" $(if $(PLAYER),--player "$(PLAYER)")

benchmark-pilot:
	@test -n "$(CB_HOME)" && test -n "$(PILOT_ID)" || (echo "set CB_HOME and PILOT_ID" && false)
	$(PY) -m callbench speech verify-models --model-root "$(ASR_ROOT)" --lock "$(ASR_LOCK)"
	$(PY) -m callbench p05 pilot-build --spec datasets/p05/pilot-v1.json --root "$(CB_HOME)/$(PILOT_ID)"
	$(PY) -m callbench p05 split --seed $(SEED) --enrollment "$(CB_HOME)/$(PILOT_ID)/enrollment.json" \
	  --out "$(CB_HOME)/$(PILOT_ID)/split.json"
	$(PY) -m callbench p05 bench-asr --exp-id "$(PILOT_ID)" --split pilot --seed $(SEED) \
	  --enrollment "$(CB_HOME)/$(PILOT_ID)/enrollment.json" --manifest "$(CB_HOME)/$(PILOT_ID)/split.json" \
	  --asr-root "$(ASR_ROOT)" --asr-lock "$(ASR_LOCK)" --baseline $(BASELINE) --candidate $(CANDIDATE)

report:
	@test -n "$(CB_HOME)" && test -n "$(EXP_ID)" || (echo "set CB_HOME and EXP_ID" && false)
	$(PY) -m callbench p05 report --exp-id "$(EXP_ID)" \
	  $(if $(wildcard $(CB_HOME)/$(EXP_ID)/enrollment.json),--enrollment "$(CB_HOME)/$(EXP_ID)/enrollment.json")

# ---- P06: release enforcement. Offline; see docs/P06.md ----
.PHONY: demo-regression demo-recovery mutations schemas-check ci-fast release-gate
COMPARISON ?=
POLICY ?= policies/pilot.toml
export HF_HUB_OFFLINE ?= 1

demo-regression:
	PYTHONPATH=src $(PY) -m callbench.controls.demos regression

demo-recovery:
	PYTHONPATH=src $(PY) -m callbench.controls.demos recovery

mutations:
	PYTHONPATH=src $(PY) -m callbench.controls.mutation_controls

schemas-check:
	PYTHONPATH=src $(PY) scripts/export_schemas_p06.py --check

# Fast offline gate for CI. Every step must succeed; a skipped test is listed by -rs.
ci-fast: lint schemas-check typecheck
	$(PY) -m ruff format --check src tests scripts
	$(PY) -m pytest -rs
	$(MAKE) mutations demo-regression demo-recovery

release-gate:
	@test -n "$(CB_HOME)" && test -n "$(COMPARISON)" || (echo "set CB_HOME and COMPARISON" && false)
	PYTHONPATH=src $(PY) -m callbench gate --comparison "$(COMPARISON)" --policy "$(POLICY)" --repo .
