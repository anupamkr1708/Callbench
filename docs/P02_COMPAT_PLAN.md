# P02 compatibility plan (written before implementation)

Authoritative base: commit 8ee56fb, tree e6e623aa (verified: ZIP SHA-256 dbe42137..., 72 files, all mode 100644).
Independent baseline in the build sandbox: 221 passed, mypy strict clean (32 files), ruff clean, demo-core OK.

## What must not move
* `logical_run_digest` of the five legacy cases = d67fcd53...b66809 -> `replay/digest.py:logical_case_view` is untouched.
* `receipt_v1` = bdeed2d9...6261 -> `scoring/receipts.py` is untouched and still booking-only.
* Legacy schema files in `schemas/` (12) and `MODELS` stay byte-identical; v2 contracts live in `MODELS_V2`
  with additive schema files under `schemas/v2/`.
* Migration 0001 is never edited; all new tables arrive in `0002_workflows.sql`.
* Isolation tests: `scoring/` imports no agent-side package; `controller/` and `testing/` never name the label class.

## Where the booking-only assumptions live, and the extension
| Assumption | Location | Extension |
|---|---|---|
| mode == contract | `RunManifest.mode` Literal | unchanged: P02 is still contract mode. Component mode is P03. |
| scope == contract-suite | `GatePolicy.scope` | unchanged value; `GatePolicyV2` adds an extended forbidden-effect vocabulary |
| Score.unit == count | `Score` | unchanged. P03 metrics use their own ratio contract (exact integer fractions). |
| bookings-only operations | `tool_operations/bookings/receipts`, `receipt_v1` | typed ledger `workflow_operations` with `op_type` discriminator + `effects`, plus per-workflow validators (`receipt_v2`). Unknown or mixed types fail closed. |
| caller acts closed set | `ActKind/CallerAct` | `CallerGraph` (v2) with an extended act vocabulary; legacy `CallerPackage` unchanged |
| label shape | `OracleLabel` | `OracleLabelV2`; router picks the scorer from persisted `case_meta.schema_version` |

## Routing rule
The store, not the case ID, decides the scorer: `case_meta(run_id, case_id, schema_version)`. A legacy store with no
`case_meta` rows routes every case to the P01 scorer. A compiled label whose type disagrees with the persisted
schema version is invalid evidence (ERROR).

## Resume rule
Runs and attempts remain append-only. `cb resume` marks stranded `running` attempts `incomplete`, records a
reconciliation row describing the durable effects of the interrupted attempt, then starts attempt n+1 in a fresh
tool namespace. Duplicate-run rejection in `execute_run` is not weakened.
