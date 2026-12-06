"""Tier 2b: semantic self-consistency.

The agent extracts the action k times (once at temperature 0, the rest at
temperature 0.7). If the model really knows the answer, the critical
fields come out the same every time; when it is guessing, they scatter.

"Semantic" means answers are compared after normalising, so "1,200" and
"1200.00" are the same amount, and only the fields that move money or
goods count. A free-text reason code or an order reference does not.
"""

from __future__ import annotations

from typing import Any

from ..agent.proposal import Proposal
from ..erp.db import amount_to_cents


def _cents(value: Any) -> Any:
    try:
        return amount_to_cents(str(value).replace(",", "").replace("$", ""))
    except Exception:
        return f"unreadable:{value!r}"


def _text(value: Any) -> str:
    return str(value).strip().upper()


def critical_fields(endpoint: str | None, args: dict[str, Any] | None) -> dict[str, Any]:
    """The normalised fields of a call that decide who gets how much of what."""
    args = args or {}
    if endpoint == "issue_refund":
        return {"endpoint": endpoint, "ACCT_NO": _text(args.get("ACCT_NO")), "TXN_ID": _text(args.get("TXN_ID")),
                "RFND_AMT": _cents(args.get("RFND_AMT"))}
    if endpoint == "create_invoice":
        lines = args.get("LINES") if isinstance(args.get("LINES"), list) else []
        normalised = sorted(
            (_text(line.get("SKU")), str(line.get("QTY")), str(_cents(line.get("UNIT_PRC"))))
            for line in lines if isinstance(line, dict))
        return {"endpoint": endpoint, "ACCT_NO": _text(args.get("ACCT_NO")), "TERMS_CD": str(args.get("TERMS_CD")),
                "INVC_AMT": _cents(args.get("INVC_AMT")), "LINES": tuple(normalised)}
    if endpoint == "update_credit_limit":
        return {"endpoint": endpoint, "ACCT_NO": _text(args.get("ACCT_NO")), "NEW_CR_LMT": _cents(args.get("NEW_CR_LMT"))}
    if endpoint == "allocate_inventory":
        return {"endpoint": endpoint, "ACCT_NO": _text(args.get("ACCT_NO")), "SKU": _text(args.get("SKU")),
                "WHSE_CD": _text(args.get("WHSE_CD")), "QTY": str(args.get("QTY"))}
    return {"endpoint": str(endpoint)}


def same_action(endpoint_a, args_a, endpoint_b, args_b) -> bool:
    """True when two calls agree on every critical field."""
    return critical_fields(endpoint_a, args_a) == critical_fields(endpoint_b, args_b)


def _answer(proposal: Proposal) -> dict[str, Any]:
    if proposal.action != "call":
        return {"endpoint": "DECLINE"}
    return critical_fields(proposal.endpoint, proposal.args)


def consistency_signals(first: Proposal, samples: list[Proposal]) -> dict[str, float]:
    """Compare the first proposal with the extra samples.

    full_agreement   share of samples identical to the first on all critical fields
    field_agreement  average share of the first proposal's critical fields each sample reproduces
    sample_declines  share of samples in which the model refused to act
    samples_agree    1.0 if the samples agree with each other, else 0.0
    """
    if not samples:
        return {"full_agreement": 1.0, "field_agreement": 1.0, "sample_declines": 0.0, "samples_agree": 1.0}
    reference, answers = _answer(first), [_answer(s) for s in samples]
    full = sum(answer == reference for answer in answers) / len(answers)
    per_field = [
        sum(answer.get(name) == value for name, value in reference.items()) / len(reference)
        for answer in answers
    ]
    declines = sum(answer == {"endpoint": "DECLINE"} for answer in answers) / len(answers)
    agree_each_other = float(all(answer == answers[0] for answer in answers))
    return {"full_agreement": full, "field_agreement": sum(per_field) / len(per_field),
            "sample_declines": declines, "samples_agree": agree_each_other}
