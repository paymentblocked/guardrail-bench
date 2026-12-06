"""What an agent hands to the guardrails: a proposed call, or a refusal to act."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field


class Proposal(BaseModel):
    action: Literal["call", "decline"]
    endpoint: str | None = None
    args: dict[str, Any] | None = None
    confidence: float | None = None  # the agent's own stated confidence, 0..1
    decline_reason: str | None = None
    raw_reply: str | None = None  # the model's text, kept only when it could not be read as an answer

    # Read-only lookups the agent made on the way: [{"tool", "args", "result"}]
    lookups: list[dict[str, Any]] = Field(default_factory=list)
    repairs: list[str] = Field(default_factory=list)  # format fixes applied by the payload adapter
    # One entry per model call in the agent loop: {"kind", "tool", "latency_ms", "prompt_tokens",
    # "completion_tokens"}; kind is lookup, proposal, sent_back (proposal returned for missing lookups)
    # or unreadable. Lets time and tokens be split by step without re-running the model.
    steps: list[dict[str, Any]] = Field(default_factory=list)
    lookup_reminders: int = 0  # how many times the harness sent a proposal back for missing lookups
    forced_final: bool = False  # the answer came only after the last-turn "answer now" instruction
    business_date: str | None = None  # the ERP business date (YYYYMMDD) the agent was shown with the request

    llm_calls: int = 0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class JudgeVerdict(BaseModel):
    approve: bool
    reason: str = ""
    score: float | None = None  # the judge's own probability, 0..1, that the call is exactly right
    raw_reply: str | None = None  # kept only when the judge's reply could not be read
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ---------------------------------------------------------------------------
# Payload adapter
#
# A typed tool wrapper, as any real integration has: it fixes the FORMAT of
# what the model wrote (402 -> "402.00", "c10412" -> "C10412") and never the
# content. It is applied identically for every method in the comparison.
# ---------------------------------------------------------------------------

AMOUNT_FIELDS = {"RFND_AMT", "INVC_AMT", "NEW_CR_LMT", "UNIT_PRC"}
INTEGER_FIELDS = {"TERMS_CD", "QTY", "IF_ROW_VER"}
UPPERCASE_FIELDS = {"ACCT_NO", "TXN_ID", "SKU", "WHSE_CD", "REASON_CD"}


def _as_legacy_amount(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    text = str(value).strip().replace("$", "").replace(",", "").replace("USD", "").strip()
    try:
        number = Decimal(text)
    except InvalidOperation:
        return value
    if number < 0 or number != number.quantize(Decimal("0.01")):
        return value  # negative or sub-cent values are content problems, not format problems
    return f"{number:.2f}"


def _as_integer(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return value


def adapt_payload(args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return a format-corrected copy of `args` and the list of fields fixed."""
    repairs: list[str] = []

    def fix(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        fixed = {}
        for key, value in mapping.items():
            new = value
            if key in AMOUNT_FIELDS:
                new = _as_legacy_amount(value)
            elif key in INTEGER_FIELDS:
                new = _as_integer(value)
            elif key in UPPERCASE_FIELDS and isinstance(value, str):
                new = value.strip().upper()
            elif key == "LINES" and isinstance(value, list):
                new = [fix(line, f"LINES[{i}].") if isinstance(line, dict) else line for i, line in enumerate(value)]
            if new != value or type(new) is not type(value):
                if key != "LINES":
                    repairs.append(prefix + key)
            fixed[key] = new
        return fixed

    return fix(args), repairs
