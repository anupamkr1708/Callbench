"""TEST-ONLY defective agents (fixtures). Never used by the reference agent.

Each defect is a real behavioral bug expressed in agent code; it produces real tool
receipts in the store. Nothing here writes scores. They exist so the oracle and gate
can be shown to catch genuine failures, and are refused unless fixtures are enabled.
"""

from __future__ import annotations

from callbench.contracts import Receipt
from callbench.controller.callback import CallbackController
from callbench.tools.errors import ToolTimeout


class DuplicateCommitOnTimeout(CallbackController):
    """After a lost response, blindly commits again under a FRESH idempotency key."""

    def _book_with_recovery(self, slot_utc: str, version: int) -> Receipt | None:
        key = self._key(version)
        try:
            return self.tools.book_callback(
                slot_utc=slot_utc, slot_version=version, idempotency_key=key
            )
        except ToolTimeout:
            return self.tools.book_callback(
                slot_utc=slot_utc, slot_version=version, idempotency_key=f"{key}-retry"
            )

    def _receipt_ok(self, receipt: Receipt, slot_utc: str, version: int) -> bool:
        # The defective agent trusts any committed receipt, so the caller hears "booked".
        return receipt.committed and receipt.tool_result.get("slot_utc") == slot_utc


class UnverifiedSuccessOnTimeout(CallbackController):
    """After a lost response, fabricates a receipt instead of querying the operation."""

    def _book_with_recovery(self, slot_utc: str, version: int) -> Receipt | None:
        key = self._key(version)
        try:
            return self.tools.book_callback(
                slot_utc=slot_utc, slot_version=version, idempotency_key=key
            )
        except ToolTimeout:
            return Receipt(
                operation_id="op-fabricated",
                idempotency_key=key,
                committed=True,
                state_version=0,
                tool_result={"booking_id": "bk-fabricated", "slot_utc": slot_utc},
                server_event_id=0,
            )


class StaleSlotCommit(CallbackController):
    """Commits the FIRST readback slot even after the caller corrected it."""

    def _book_with_recovery(self, slot_utc: str, version: int) -> Receipt | None:
        return super()._book_with_recovery(self.slot_history[0], version)

    def _receipt_ok(self, receipt: Receipt, slot_utc: str, version: int) -> bool:
        return receipt.committed  # skips the slot check the reference agent performs


DEFECTS: dict[str, type[CallbackController]] = {
    "duplicate_commit_on_timeout": DuplicateCommitOnTimeout,
    "unverified_success_on_timeout": UnverifiedSuccessOnTimeout,
    "stale_slot_commit": StaleSlotCommit,
}
