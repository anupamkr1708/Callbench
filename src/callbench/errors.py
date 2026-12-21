"""Structured errors. Every error carries a stable machine-readable code."""

from __future__ import annotations

from typing import Any


class CallBenchError(Exception):
    code = "error"

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "error", "code": self.code, "message": self.message}
        if self.details is not None:
            out["details"] = self.details
        return out


class ContractError(CallBenchError):
    code = "contract_invalid"


class LabelError(ContractError):
    code = "label_invalid"


class DatasetError(CallBenchError):
    code = "dataset_invalid"


class StorageError(CallBenchError):
    code = "storage_error"


class HarnessError(CallBenchError):
    code = "harness_error"


class BranchMissing(HarnessError):
    code = "caller_branch_missing"


class ScorerError(CallBenchError):
    code = "scorer_error"


class FixtureNotAllowed(CallBenchError):
    code = "fixture_not_allowed"


class UnknownAgent(CallBenchError):
    code = "unknown_agent"


class PolicyError(CallBenchError):
    code = "policy_invalid"


class RecoveryError(CallBenchError):
    code = "recovery_error"


class BackupError(CallBenchError):
    code = "backup_invalid"


class SpeechToolError(CallBenchError):
    code = "speech_tool_error"


class AudioError(CallBenchError):
    code = "audio_decode_failed"


class AssetError(CallBenchError):
    code = "asset_integrity"


class ModelAssetError(CallBenchError):
    code = "model_asset_invalid"
