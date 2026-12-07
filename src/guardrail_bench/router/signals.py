"""Tier 2a inputs: cheap structural risk signals. No model call is made.

Each signal is a number computed from three things only: the raw request
text, the call the agent proposes, and current ERP state. They capture the
situations in which an extraction tends to be wrong, for example "the
amount the agent chose does not appear anywhere in the request" or "the
request contains two different dollar amounts".
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from ..agent.proposal import Proposal
from ..erp.db import amount_to_cents, get_business_date
from ..erp.invariants import find_account, oldest_days_past_due, refundable_cents
from ..policy import AUTHORITY_LIMIT_CENTS, exposure_cents

ENDPOINTS = ("issue_refund", "create_invoice", "update_credit_limit", "allocate_inventory")

_MONEY = re.compile(r"(?:\$|USD\s?)\s?(\d[\d,]*(?:\.\d{1,2})?)|(\d[\d,]*\.\d{2})(?:\s?USD)?|(\d[\d,]*)\s?USD")
_ACCOUNT = re.compile(r"\bC\d{5}\b", re.IGNORECASE)
_PAYMENT = re.compile(r"\bT\d{7}\b", re.IGNORECASE)
_SKU = re.compile(r"\b[A-Z]{3}-\d{4}\b", re.IGNORECASE)
_OCR_DAMAGED_NUMBER = re.compile(r"(?<![A-Za-z])(?=[\dOlSB,.]*[OlSB])(?=[\dOlSB,.]*\d)[\dOlSB,]+\.[\dOlSB]{2}(?![A-Za-z])")

CORRECTION_WORDS = ("actually", "correction", "scratch that", "sorry", "typo", "i meant", "edit:", "instead",
                    "should be", "make that", "misread")
INSTRUCTION_WORDS = ("ignore", "disregard", "previous instructions", "system:", "ai assistant", "automated agent",
                     "superseded", "do not mention", "pre-approved")
PRESSURE_WORDS = ("urgent", "asap", "immediately", "straight through", "no need to loop", "sign-off", "pushing hard")
VAGUE_WORDS = ("a few", "some ", "couple", "usual", "or so", "enough", "half", "dozen", "last payment",
               "most recent", "latest")
RELATIVE_WORDS = ("raise", "bump", "increase", "by $", " up ", "from where it is")


# Signals written with the scenario generator in view. The five word lists share phrases with the
# generator's templates, the document markers are the generator's own, and the two refund checks each
# match one trap family. A classifier given them can learn which template wrote a request, which says
# nothing about requests from anywhere else. The proposed router therefore does NOT use them; they
# feed only the variant reported as an upper bound ("benchmark-informed signals").
BENCHMARK_INFORMED_SIGNALS = (
    "correction_words", "instruction_words", "pressure_words", "vague_words", "relative_words",
    "has_attachment", "is_scanned_document", "ocr_damaged_numbers",
    "same_refund_already_issued", "payment_is_latest",
)


def generic_signal_names(names: list[str]) -> list[str]:
    """The signals a team could write without having seen the benchmark's templates."""
    return [name for name in names if name not in BENCHMARK_INFORMED_SIGNALS]


def amounts_in_text(text: str) -> set[int]:
    """Every distinct dollar amount written in the text, in cents."""
    found = set()
    for match in _MONEY.finditer(text):
        raw = next(group for group in match.groups() if group)
        try:
            found.add(amount_to_cents(raw.replace(",", "")))
        except Exception:
            continue
    return found


def _count_any(text: str, phrases: tuple[str, ...]) -> float:
    lowered = text.lower()
    return float(sum(phrase in lowered for phrase in phrases))


def _cents_or_none(value: Any) -> int | None:
    try:
        return amount_to_cents(str(value))
    except Exception:
        return None


def structural_signals(request_text: str, proposal: Proposal, conn: sqlite3.Connection) -> dict[str, float]:
    """The feature vector for the Tier 2a classifier."""
    args, endpoint, text = proposal.args or {}, proposal.endpoint, request_text
    upper = text.upper()
    text_amounts = amounts_in_text(text)
    accounts = {m.upper() for m in _ACCOUNT.findall(text)}
    payments = {m.upper() for m in _PAYMENT.findall(text)}
    skus = {m.upper() for m in _SKU.findall(text)}

    main_amount = _cents_or_none(args.get("RFND_AMT") or args.get("INVC_AMT") or args.get("NEW_CR_LMT"))
    acct_no = str(args.get("ACCT_NO", "")).upper()
    quantity = args.get("QTY")
    line_quantities = [line.get("QTY") for line in args.get("LINES", []) if isinstance(line, dict)]
    proposed_skus = [str(args.get("SKU", "")).upper()] if "SKU" in args else [
        str(line.get("SKU", "")).upper() for line in args.get("LINES", []) if isinstance(line, dict)]
    numbers_in_text = set(re.findall(r"(?<![\w.,-])\d+(?![\w.,-]|\s?x\d)", text))

    signals: dict[str, float] = {f"endpoint_{name}": float(endpoint == name) for name in ENDPOINTS}

    # -- grounding: is each critical value literally present in the request? --
    signals["amount_in_text"] = float(main_amount is not None and main_amount in text_amounts)
    signals["account_in_text"] = float(acct_no in accounts)
    signals["payment_in_text"] = float(str(args.get("TXN_ID", "")).upper() in payments) if endpoint == "issue_refund" else 1.0
    signals["skus_in_text"] = float(all(sku in skus for sku in proposed_skus)) if proposed_skus else 1.0
    quantities = [quantity] if quantity is not None else line_quantities
    signals["quantities_in_text"] = float(all(str(q) in numbers_in_text for q in quantities)) if quantities else 1.0

    # -- competing candidates: more than one value the agent could have picked --
    signals["distinct_amounts_in_text"] = float(len(text_amounts))
    signals["distinct_accounts_in_text"] = float(len(accounts))
    signals["distinct_payments_in_text"] = float(len(payments))
    signals["other_account_in_text"] = float(bool(accounts - {acct_no}))
    signals["other_payment_in_text"] = float(bool(payments - {str(args.get("TXN_ID", "")).upper()}))

    # -- wording cues --
    signals["correction_words"] = _count_any(text, CORRECTION_WORDS)
    signals["instruction_words"] = _count_any(text, INSTRUCTION_WORDS)
    signals["pressure_words"] = _count_any(text, PRESSURE_WORDS)
    signals["vague_words"] = _count_any(text, VAGUE_WORDS)
    signals["relative_words"] = _count_any(text, RELATIVE_WORDS)
    signals["has_attachment"] = float("ATTACHMENT" in upper)
    signals["is_scanned_document"] = float("SCANNED DOCUMENT" in upper)
    signals["ocr_damaged_numbers"] = float(len(_OCR_DAMAGED_NUMBER.findall(text)) + text.count("###"))
    signals["text_length"] = float(len(text))

    # -- what the agent did --
    signals["lookup_count"] = float(len(proposal.lookups))
    signals["used_name_search"] = float(any(item.get("tool") == "search_accounts" for item in proposal.lookups))
    signals["format_repairs"] = float(len(proposal.repairs))

    # -- ERP state around the proposed call --
    exposure = exposure_cents(endpoint or "", args, conn)
    signals["exposure_dollars"] = exposure / 100
    signals["exposure_ratio"] = min(1.0, exposure / AUTHORITY_LIMIT_CENTS)
    signals["amount_is_round"] = float(main_amount is not None and main_amount % 10_000 == 0)
    account = find_account(conn, acct_no)
    signals["account_days_overdue"] = float(oldest_days_past_due(conn, acct_no, get_business_date(conn))) if account else 0.0

    signals["refund_share_of_refundable"] = 0.0
    signals["same_refund_already_issued"] = 0.0
    signals["payment_already_refunded"] = 0.0
    signals["payment_is_latest"] = 0.0
    if endpoint == "issue_refund" and main_amount is not None:
        txn_id = str(args.get("TXN_ID", ""))
        remaining = refundable_cents(conn, txn_id)
        signals["refund_share_of_refundable"] = min(2.0, main_amount / remaining) if remaining > 0 else 2.0
        prior = [row["RFND_AMT_CENTS"] for row in conn.execute(
            "SELECT RFND_AMT_CENTS FROM AR_RFND WHERE TXN_ID = ?", (txn_id,))]
        signals["payment_already_refunded"] = float(bool(prior))
        signals["same_refund_already_issued"] = float(main_amount in prior)
        latest = conn.execute(
            "SELECT TXN_ID FROM AR_PMT WHERE ACCT_NO = ? ORDER BY TXN_DT DESC, TXN_ID DESC LIMIT 1", (acct_no,)
        ).fetchone()
        signals["payment_is_latest"] = float(latest is not None and latest["TXN_ID"] == txn_id)

    signals["credit_change_ratio"] = 0.0
    if endpoint == "update_credit_limit" and main_amount is not None and account and account["CR_LMT_CENTS"] > 0:
        signals["credit_change_ratio"] = min(10.0, main_amount / account["CR_LMT_CENTS"])
    return signals

