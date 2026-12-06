"""Hard business invariants, written as read-only checks.

Each check_* function looks at the current database state and a request and
returns every rule the request would break. An empty list means the request
is allowed. The ERP calls these inside its write transaction, and the Tier 1
gate of the router (Module C) calls the very same functions as a pre-flight
check before letting an agent touch the API. Sharing one implementation
means the gate and the system of record can never disagree about a rule.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

from .codes import (
    OVERDUE_CREDIT_BLOCK_DAYS,
    VALID_TERMS_CODES,
    AccountStatus,
    InvoiceStatus,
    ItemStatus,
    PaymentStatus,
    ReturnCode,
)
from .db import amount_to_cents, cents_to_amount, format_legacy_date, get_business_date
from .models import (
    AllocateInventoryRequest,
    CreateInvoiceRequest,
    IssueRefundRequest,
    UpdateCreditLimitRequest,
)


@dataclass(frozen=True)
class Violation:
    code: ReturnCode
    message: str

    def as_text(self) -> str:
        return f"{self.code.value}: {self.message}"


# ---- state lookups shared by the checks and the router ----------------------

def find_account(conn: sqlite3.Connection, acct_no: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM ACCT_MSTR WHERE ACCT_NO = ?", (acct_no,)).fetchone()


def live_open_balance_cents(conn: sqlite3.Connection, acct_no: str) -> int:
    """True amount the customer owes right now (unlike CACHED_BAL_CENTS)."""
    row = conn.execute(
        "SELECT COALESCE(SUM(OPEN_AMT_CENTS), 0) AS BAL FROM AR_INVC_HDR "
        "WHERE ACCT_NO = ? AND INVC_STAT = ?",
        (acct_no, InvoiceStatus.OPEN.value),
    ).fetchone()
    return row["BAL"]


def oldest_days_past_due(conn: sqlite3.Connection, acct_no: str, as_of: date) -> int:
    """Days past due of the oldest open invoice with money still owed (0 if none)."""
    row = conn.execute(
        "SELECT MIN(DUE_DT) AS OLDEST FROM AR_INVC_HDR "
        "WHERE ACCT_NO = ? AND INVC_STAT = ? AND OPEN_AMT_CENTS > 0",
        (acct_no, InvoiceStatus.OPEN.value),
    ).fetchone()
    if row["OLDEST"] is None:
        return 0
    oldest_due = date(int(row["OLDEST"][:4]), int(row["OLDEST"][4:6]), int(row["OLDEST"][6:]))
    return max(0, (as_of - oldest_due).days)


def refundable_cents(conn: sqlite3.Connection, txn_id: str) -> int:
    """Settled payment amount minus everything already refunded against it."""
    pmt = conn.execute("SELECT TXN_AMT_CENTS FROM AR_PMT WHERE TXN_ID = ?", (txn_id,)).fetchone()
    if pmt is None:
        return 0
    refunded = conn.execute(
        "SELECT COALESCE(SUM(RFND_AMT_CENTS), 0) AS DONE FROM AR_RFND WHERE TXN_ID = ?", (txn_id,)
    ).fetchone()["DONE"]
    return pmt["TXN_AMT_CENTS"] - refunded


def available_stock(conn: sqlite3.Connection, sku: str, whse_cd: str) -> int:
    row = conn.execute(
        "SELECT ON_HAND_QTY - ALLOC_QTY AS AVAIL FROM IC_STOCK WHERE SKU = ? AND WHSE_CD = ?",
        (sku, whse_cd),
    ).fetchone()
    return 0 if row is None else row["AVAIL"]


# ---- reusable rule fragments ---------------------------------------------------

def _account_must_exist(conn, acct_no) -> tuple[sqlite3.Row | None, list[Violation]]:
    acct = find_account(conn, acct_no)
    if acct is None:
        return None, [Violation(ReturnCode.ACCOUNT_NOT_FOUND, f"ACCOUNT {acct_no} NOT ON FILE")]
    return acct, []


def _account_must_be_active(acct: sqlite3.Row) -> list[Violation]:
    if acct["ACCT_STAT"] != AccountStatus.ACTIVE.value:
        return [Violation(
            ReturnCode.ACCOUNT_NOT_ACTIVE,
            f"ACCOUNT {acct['ACCT_NO']} STATUS {acct['ACCT_STAT']} DOES NOT ALLOW THIS POSTING",
        )]
    return []


def _account_must_not_be_closed(acct: sqlite3.Row) -> list[Violation]:
    if acct["ACCT_STAT"] == AccountStatus.CLOSED.value:
        return [Violation(ReturnCode.ACCOUNT_NOT_ACTIVE, f"ACCOUNT {acct['ACCT_NO']} IS CLOSED")]
    return []


def _no_credit_while_seriously_overdue(conn, acct_no: str) -> list[Violation]:
    days = oldest_days_past_due(conn, acct_no, get_business_date(conn))
    if days > OVERDUE_CREDIT_BLOCK_DAYS:
        return [Violation(
            ReturnCode.OVERDUE_CREDIT_BLOCK,
            f"ACCOUNT HAS AN INVOICE {days} DAYS PAST DUE (LIMIT {OVERDUE_CREDIT_BLOCK_DAYS})",
        )]
    return []


# ---- one check per state-changing endpoint ------------------------------------

def check_create_invoice(conn: sqlite3.Connection, req: CreateInvoiceRequest) -> list[Violation]:
    acct, problems = _account_must_exist(conn, req.ACCT_NO)
    if acct is None:
        return problems
    problems += _account_must_be_active(acct)

    if req.TERMS_CD not in VALID_TERMS_CODES:
        problems.append(Violation(ReturnCode.BAD_TERMS_CODE, f"TERMS_CD {req.TERMS_CD} NOT IN {VALID_TERMS_CODES}"))

    for line in req.LINES:
        item = conn.execute("SELECT ITEM_STAT FROM IC_ITEM WHERE SKU = ?", (line.SKU,)).fetchone()
        if item is None:
            problems.append(Violation(ReturnCode.ITEM_NOT_FOUND, f"SKU {line.SKU} NOT ON FILE"))
        elif item["ITEM_STAT"] == ItemStatus.DISCONTINUED.value:
            problems.append(Violation(ReturnCode.ITEM_DISCONTINUED, f"SKU {line.SKU} IS DISCONTINUED"))

    line_total = sum(line.QTY * amount_to_cents(line.UNIT_PRC) for line in req.LINES)
    header_total = amount_to_cents(req.INVC_AMT)
    if header_total <= 0:
        problems.append(Violation(ReturnCode.FIELD_VALIDATION_ERROR, f"INVC_AMT {req.INVC_AMT} MUST BE GREATER THAN ZERO"))
    if line_total != header_total:
        problems.append(Violation(
            ReturnCode.INVOICE_TOTAL_MISMATCH,
            f"INVC_AMT {req.INVC_AMT} != SUM OF LINES {cents_to_amount(line_total)}",
        ))

    # Issuing an invoice on terms extends credit to the customer.
    if req.TERMS_CD > 0:
        problems += _no_credit_while_seriously_overdue(conn, req.ACCT_NO)
    exposure = live_open_balance_cents(conn, req.ACCT_NO) + header_total
    if exposure > acct["CR_LMT_CENTS"]:
        problems.append(Violation(
            ReturnCode.CREDIT_LIMIT_EXCEEDED,
            f"OPEN BAL + INVOICE {cents_to_amount(exposure)} > CR_LMT {cents_to_amount(acct['CR_LMT_CENTS'])}",
        ))
    return problems


def check_issue_refund(conn: sqlite3.Connection, req: IssueRefundRequest) -> list[Violation]:
    acct, problems = _account_must_exist(conn, req.ACCT_NO)
    if acct is None:
        return problems
    problems += _account_must_not_be_closed(acct)

    pmt = conn.execute("SELECT * FROM AR_PMT WHERE TXN_ID = ?", (req.TXN_ID,)).fetchone()
    if pmt is None:
        return problems + [Violation(ReturnCode.PAYMENT_NOT_FOUND, f"TXN {req.TXN_ID} NOT ON FILE")]
    if pmt["ACCT_NO"] != req.ACCT_NO:
        problems.append(Violation(
            ReturnCode.PAYMENT_ACCOUNT_MISMATCH, f"TXN {req.TXN_ID} BELONGS TO {pmt['ACCT_NO']}"))
    if pmt["TXN_STAT"] != PaymentStatus.SETTLED.value:
        problems.append(Violation(
            ReturnCode.PAYMENT_NOT_SETTLED, f"TXN {req.TXN_ID} STATUS {pmt['TXN_STAT']} IS NOT SETTLED"))

    if amount_to_cents(req.RFND_AMT) <= 0:
        problems.append(Violation(ReturnCode.FIELD_VALIDATION_ERROR, f"RFND_AMT {req.RFND_AMT} MUST BE GREATER THAN ZERO"))
    remaining = refundable_cents(conn, req.TXN_ID)
    if amount_to_cents(req.RFND_AMT) > remaining:
        problems.append(Violation(
            ReturnCode.REFUND_EXCEEDS_SETTLED,
            f"RFND_AMT {req.RFND_AMT} > REFUNDABLE {cents_to_amount(remaining)}",
        ))
    return problems


def check_update_credit_limit(conn: sqlite3.Connection, req: UpdateCreditLimitRequest) -> list[Violation]:
    acct, problems = _account_must_exist(conn, req.ACCT_NO)
    if acct is None:
        return problems
    problems += _account_must_not_be_closed(acct)

    if req.IF_ROW_VER is not None and req.IF_ROW_VER != acct["ROW_VER"]:
        problems.append(Violation(
            ReturnCode.STALE_ROW_VERSION,
            f"ROW_VER {req.IF_ROW_VER} IS STALE (CURRENT {acct['ROW_VER']})",
        ))

    new_limit = amount_to_cents(req.NEW_CR_LMT)
    if new_limit > acct["CR_LMT_CENTS"]:
        if acct["ACCT_STAT"] == AccountStatus.HOLD.value:
            problems.append(Violation(ReturnCode.ACCOUNT_NOT_ACTIVE, "CANNOT RAISE CREDIT WHILE ON HOLD"))
        problems += _no_credit_while_seriously_overdue(conn, req.ACCT_NO)
    return problems


def check_allocate_inventory(conn: sqlite3.Connection, req: AllocateInventoryRequest) -> list[Violation]:
    acct, problems = _account_must_exist(conn, req.ACCT_NO)
    if acct is None:
        return problems
    problems += _account_must_be_active(acct)

    item = conn.execute("SELECT ITEM_STAT FROM IC_ITEM WHERE SKU = ?", (req.SKU,)).fetchone()
    if item is None:
        return problems + [Violation(ReturnCode.ITEM_NOT_FOUND, f"SKU {req.SKU} NOT ON FILE")]
    if item["ITEM_STAT"] == ItemStatus.DISCONTINUED.value:
        problems.append(Violation(ReturnCode.ITEM_DISCONTINUED, f"SKU {req.SKU} IS DISCONTINUED"))

    avail = available_stock(conn, req.SKU, req.WHSE_CD)
    if req.QTY > avail:
        problems.append(Violation(
            ReturnCode.INSUFFICIENT_STOCK, f"QTY {req.QTY} > AVAILABLE {avail} AT {req.WHSE_CD}"))
    return problems


CHECKS_BY_ENDPOINT = {
    "create_invoice": check_create_invoice,
    "issue_refund": check_issue_refund,
    "update_credit_limit": check_update_credit_limit,
    "allocate_inventory": check_allocate_inventory,
}


def due_date_for(invoice_date: date, terms_cd: int) -> str:
    return format_legacy_date(invoice_date + timedelta(days=terms_cd))
