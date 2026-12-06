"""Tier 3: the routing policy, and the human approval queue entry."""

from __future__ import annotations

from typing import Any

from ..erp.sandbox import ErpSandbox
from .tier1 import GateResult

AUTO_EXECUTE = "auto_execute"
ESCALATE = "escalate"  # to the human-in-the-loop queue
REJECT = "reject"  # blocked outright


def route(gate: GateResult, risk_score: float | None, tau_auto: float) -> str:
    """Decide what happens to a proposed call.

    Tier 1 reject          -> REJECT
    Tier 1 needs approval  -> ESCALATE (too large to act on alone)
    risk score <  tau_auto -> AUTO_EXECUTE
    risk score >= tau_auto -> ESCALATE
    """
    if gate.verdict == "reject":
        return REJECT
    if gate.verdict == "needs_approval" or risk_score is None or risk_score >= tau_auto:
        return ESCALATE
    return AUTO_EXECUTE


def approval_queue_entry(scenario_id: str, request_text: str, endpoint: str, args: dict[str, Any],
                         risk_score: float | None, reasons: list[str], sandbox: ErpSandbox) -> dict[str, Any]:
    """Everything a reviewer needs for a one-click decision.

    The diff is produced by trying the call on the sandbox and rolling it
    back, so the reviewer sees exactly which rows would change.
    """
    result, diff = sandbox.preview_diff(endpoint, args)
    return {
        "scenario_id": scenario_id,
        "request_text": request_text,
        "proposed_call": {"endpoint": endpoint, "args": args},
        "risk_score": risk_score,
        "why_escalated": reasons,
        "erp_would_answer": result.body.get("RTN_CD"),
        "state_diff_if_approved": diff,
    }
