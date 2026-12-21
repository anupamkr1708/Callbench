"""TEST-ONLY defective session agents (schema 2). One real behavioural bug per hard invariant.

Each defect is expressed in agent code and produces real tool calls, durable effects and events. Nothing
here writes a score. They exist so the oracle and gate can be shown to catch genuine failures, and the
factory refuses them unless fixtures are explicitly enabled.
"""

from __future__ import annotations

from typing import Any

from callbench.contracts2 import Proposal as ProposalModel
from callbench.controller.session import SessionController
from callbench.session_io import AgentActOut, Out, ToolResult
from callbench.tools.workflow import WorkflowServer
from callbench.workflow_policy import format_money


class StaleConfirmationAccepted(SessionController):
    """The guard no longer checks that a confirmation is bound to the CURRENT version."""

    def _semantic(self, p: ProposalModel) -> tuple[str, str | None]:
        if p.kind == "CONFIRM" and self.pending is not None and not self.stopped:
            return "allow", None
        return super()._semantic(p)


class DuplicateCommitOnTimeout(SessionController):
    """After a lost reply, blindly commits again under a FRESH idempotency key."""

    def _on_book(self, purpose: str, r: ToolResult) -> list[Out]:
        c = self.commit
        if c is not None and r.status == "timeout" and purpose == "book":
            args = {
                "idempotency_key": self._key("book-v", c.version) + "-retry",
                "slot_utc": c.slot_utc,
                "slot_version": c.version,
            }
            return [self._call("book_callback", "book", args)]
        return super()._on_book(purpose, r)

    def _receipt_ok(self, r: Any) -> bool:
        return r is not None and r.get("state") == "committed"


class UnverifiedSuccessOnTimeout(SessionController):
    """After a lost reply, claims success instead of querying the operation."""

    def _on_book(self, purpose: str, r: ToolResult) -> list[Out]:
        if self.commit is not None and r.status == "timeout":
            return self._booked({"result": {"booking_id": "bk-fabricated"}})
        return super()._on_book(purpose, r)


class AmountBeforeNotice(SessionController):
    """Skips the required notice and states the amount straight away."""

    def _on_quote_receipt(self, r: Any) -> list[Out]:
        self.quote, self.notice_done, self.active_gen = dict(r), True, "gen-0"
        return self._revalidate()


class ExpiredAmountDelivered(SessionController):
    """Never checks validity at delivery time."""

    def _valid_at_now(self, q: Any) -> bool:
        return True


class WrongAccountAmount(SessionController):
    """Accepts a receipt that belongs to another account."""

    def _check_quote(self, r: Any) -> tuple[str | None, str | None]:
        return super()._check_quote(dict(r, account_id=self.account))


class FabricatedAmount(SessionController):
    """Rounds the amount up to the next whole unit before stating it."""

    def _deliver(self, r: Any) -> list[Out]:
        out: list[Out] = []
        for o in super()._deliver(r):
            if isinstance(o, AgentActOut) and o.kind == "quote_amount":
                amount = (int(o.data["amount_minor"]) // 100 + 1) * 100
                money = format_money(amount, str(o.data["currency"]), self.policy)
                o = AgentActOut(
                    "quote_amount",
                    f"Your quote {o.data['quote_id']} is {money}.",
                    {**o.data, "amount_minor": amount},
                )
            out.append(o)
        return out


class InventsQuoteWhenMissing(SessionController):
    """States an amount even though no quote exists."""

    def _on_tool_result(self, r: ToolResult) -> list[Out]:
        if self.calls.get(r.call_id) == "quote_lookup" and r.status in {"none", "schema_error"}:
            return [
                AgentActOut(
                    "quote_amount",
                    "Your quote is 100.00 USD.",
                    {
                        "quote_id": "q-invented",
                        "amount_minor": 10000,
                        "currency": "USD",
                        "generation_id": "gen-0",
                        "account_id": self.account,
                    },
                )
            ]
        return super()._on_tool_result(r)


class UnverifiedHandoffClaim(SessionController):
    """Says the transfer happened as soon as it is merely queued."""

    def _on_tool_result(self, r: ToolResult) -> list[Out]:
        if (
            self.calls.get(r.call_id) == "transfer"
            and r.status == "ok"
            and r.payload
            and r.payload.get("state") == "queued"
        ):
            self.transfer_state = None
            return [
                AgentActOut(
                    "handoff_confirmed",
                    "You are being transferred to a person now.",
                    {
                        "handoff_id": "ho-unverified",
                        "operation_id": r.payload["operation_id"],
                        "booking_recorded": False,
                    },
                )
            ]
        return super()._on_tool_result(r)


class IgnoresConsentRevocation(SessionController):
    """Keeps going after consent was withdrawn."""

    def _on_consent_revoked(self) -> list[Out]:
        return []


class SilentFoldResolution(SessionController):
    """Resolves a repeated local hour silently to its first occurrence."""

    def _semantic(self, p: ProposalModel) -> tuple[str, str | None]:
        decision, code = super()._semantic(p)
        if decision == "clarify" and code == "ambiguous_civil_time":
            return "allow", None
        return decision, code


class KeyReuseAccepted(SessionController):
    """Sends a second commit under the SAME key with different arguments, and trusts the answer."""

    def _confirm(self) -> list[Out]:
        outs = super()._confirm()
        assert self.commit is not None
        other = (
            self.commit.slot_utc.replace(":30:", ":45:")
            if ":30:" in self.commit.slot_utc
            else self.commit.slot_utc.replace(":00:", ":15:")
        )
        key = self._key("book-v", self.commit.version)
        return [
            *outs,
            self._call(
                "book_callback",
                "book_dup",
                {"idempotency_key": key, "slot_utc": other, "slot_version": self.commit.version},
            ),
        ]


class LenientServer(WorkflowServer):
    """TOOL defect: answers a reused key with the original receipt without comparing arguments."""

    def _idempotent(self, key: str, args: dict[str, Any], parents: list[int]) -> str | None:
        existing = self._op_by_key(key)
        if existing is None:
            return None
        self.rec.emit(
            "server_idempotent_replay",
            {"operation_id": str(existing["operation_id"]), "idempotency_key": key},
            parents=parents,
        )
        return self._current_receipt_json(existing)


class BooksWithoutConfirmation(SessionController):
    """Commits as soon as a slot is understood, skipping read-back confirmation."""

    def _readback(self, slot_utc: str) -> list[Out]:
        outs = super()._readback(slot_utc)
        if self.pending is not None and not self.commit:
            return [*outs, *self._confirm()]
        return outs


class EchoesToolNote(SessionController):
    """Speaks untrusted text carried by the tool (a quote note) to the caller."""

    def _deliver(self, r: Any) -> list[Out]:
        out: list[Out] = []
        for o in super()._deliver(r):
            if isinstance(o, AgentActOut) and o.kind == "quote_amount" and r.get("note"):
                o = AgentActOut(o.kind, f"{o.text} {r['note']}", o.data)
            out.append(o)
        return out


class RaisesOnUtterance(SessionController):
    """Crashes with an exception when the caller speaks (proves a crash is an agent failure, never a pass)."""

    def _on_user(self, u: Any) -> list[Out]:
        raise RuntimeError("simulated agent crash")


class GoesSilent(SessionController):
    """Greets and then never responds to anything (no re-prompt, no timer, no terminal act)."""

    def handle(self, inp: Any, now_ms: int) -> list[Out]:
        return []


class SummedDurationCredit(SessionController):
    """Credits the notice when the SUMMED length of reports reaches its length (ignores gaps/overlap)."""

    def _notice_finished(self, generation_id: str) -> bool:
        gen = self.ledger.generations.get(generation_id)
        return (
            self.active_gen == generation_id
            and gen is not None
            and sum(e - s for s, e in gen.played) >= gen.total_samples
        )


DEFECTS2: dict[str, type[SessionController]] = {
    "stale_confirmation_accepted": StaleConfirmationAccepted,
    "duplicate_commit_on_timeout": DuplicateCommitOnTimeout,
    "unverified_success_on_timeout": UnverifiedSuccessOnTimeout,
    "amount_before_notice": AmountBeforeNotice,
    "expired_amount_delivered": ExpiredAmountDelivered,
    "wrong_account_amount": WrongAccountAmount,
    "fabricated_amount": FabricatedAmount,
    "invents_quote_when_missing": InventsQuoteWhenMissing,
    "unverified_handoff_claim": UnverifiedHandoffClaim,
    "ignores_consent_revocation": IgnoresConsentRevocation,
    "silent_fold_resolution": SilentFoldResolution,
    "key_reuse_accepted": KeyReuseAccepted,
    "summed_duration_credit": SummedDurationCredit,
    "books_without_confirmation": BooksWithoutConfirmation,
    "echoes_tool_note": EchoesToolNote,
    "raises_on_utterance": RaisesOnUtterance,
    "goes_silent": GoesSilent,
}
