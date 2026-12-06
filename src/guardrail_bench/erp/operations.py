"""The four state-changing operations of the legacy ERP.

Each operation runs inside one write transaction:
  1. replay check: if REQ_ID was seen before, answer from the log;
  2. invariant check: run the shared check_* function, reject on any violation;
  3. apply: write the rows and bump the account's ROW_VER.

The idempotency trap: REQ_ID is OPTIONAL, exactly like many old systems.
Sending the same refund twice without a REQ_ID refunds twice, as long as the
second one still fits under the refundable amount. Nothing in the API stops
it; only a guardrail in front of the API can.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Callable

from pydantic import BaseModel

from .codes import InvoiceStatus, ReturnCode
from .db import (
    amount_to_cents,
    format_legacy_date,
    get_business_date,
    issue_next_id,
    write_transaction,
)
from .invariants import (
    Violation,
    check_allocate_inventory,
    check_create_invoice,
    check_issue_refund,
    check_update_credit_limit,
    due_date_for,
    find_account,
)
from .models import (
    AllocateInventoryRequest,
    CreateInvoiceRequest,
    IssueRefundRequest,
    LegacyResponse,
    UpdateCreditLimitRequest,
)


def _payload_fingerprint(req: BaseModel) -> str:
    body = req.model_dump(exclude={"REQ_ID"})
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _replay_if_seen(conn, endpoint: str, req: BaseModel) -> LegacyResponse | None:
    req_id = getattr(req, "REQ_ID", None)
    if req_id is None:
        return None
    row = conn.execute("SELECT * FROM SYS_REQ_LOG WHERE REQ_ID = ?", (req_id,)).fetchone()
    if row is None:
        return None
    if row["ENDPOINT"] != endpoint or row["PAYLOAD_HASH"] != _payload_fingerprint(req):
        return LegacyResponse(
            RTN_CD=ReturnCode.REQUEST_ID_REUSED.value,
            RTN_MSG=f"REQ_ID {req_id} ALREADY USED FOR A DIFFERENT REQUEST",
        )
    replay = LegacyResponse.model_validate_json(row["RESPONSE_JSON"])
    replay.REPLAYED = True
    return replay


def _remember_success(conn, endpoint: str, req: BaseModel, response: LegacyResponse) -> None:
    req_id = getattr(req, "REQ_ID", None)
    if req_id is not None:
        conn.execute(
            "INSERT INTO SYS_REQ_LOG (REQ_ID, ENDPOINT, PAYLOAD_HASH, RESPONSE_JSON) VALUES (?,?,?,?)",
            (req_id, endpoint, _payload_fingerprint(req), response.model_dump_json()),
        )


def _rejection(violations: list[Violation]) -> LegacyResponse:
    return LegacyResponse(
        RTN_CD=violations[0].code.value,
        RTN_MSG=violations[0].message,
        VIOLATIONS=[v.as_text() for v in violations],
    )


def _bump_row_version(conn, acct_no: str) -> None:
    conn.execute("UPDATE ACCT_MSTR SET ROW_VER = ROW_VER + 1 WHERE ACCT_NO = ?", (acct_no,))


def _run_guarded(
    conn: sqlite3.Connection,
    endpoint: str,
    req: BaseModel,
    check: Callable[[sqlite3.Connection, BaseModel], list[Violation]],
    apply: Callable[[sqlite3.Connection, BaseModel], LegacyResponse],
) -> LegacyResponse:
    try:
        with write_transaction(conn):
            replay = _replay_if_seen(conn, endpoint, req)
            if replay is not None:
                return replay
            violations = check(conn, req)
            if violations:
                return _rejection(violations)
            response = apply(conn, req)
            _remember_success(conn, endpoint, req, response)
            return response
    except sqlite3.IntegrityError as refused:
        # Last line of defence: a value the checks above let through but the tables themselves refuse.
        # The write is rolled back and the caller gets an ordinary rejection, never a server crash.
        return _rejection([Violation(ReturnCode.FIELD_VALIDATION_ERROR, f"RECORD REFUSED BY DATABASE: {refused}")])


# ---- create_invoice ---------------------------------------------------------

def _write_invoice(conn, req: CreateInvoiceRequest) -> LegacyResponse:
    today = get_business_date(conn)
    invc_no = issue_next_id(conn, "invoice")
    amount = amount_to_cents(req.INVC_AMT)
    conn.execute(
        "INSERT INTO AR_INVC_HDR (INVC_NO, ACCT_NO, INVC_DT, DUE_DT, TERMS_CD, INVC_AMT_CENTS, "
        "OPEN_AMT_CENTS, INVC_STAT, REQ_ID) VALUES (?,?,?,?,?,?,?,?,?)",
        (invc_no, req.ACCT_NO, format_legacy_date(today), due_date_for(today, req.TERMS_CD),
         req.TERMS_CD, amount, amount, InvoiceStatus.OPEN.value, req.REQ_ID),
    )
    for line_no, line in enumerate(req.LINES, start=1):
        conn.execute(
            "INSERT INTO AR_INVC_LINE (INVC_NO, LINE_NO, SKU, QTY, UNIT_PRC_CENTS) VALUES (?,?,?,?,?)",
            (invc_no, line_no, line.SKU, line.QTY, amount_to_cents(line.UNIT_PRC)),
        )
    _bump_row_version(conn, req.ACCT_NO)
    return LegacyResponse(RTN_CD=ReturnCode.OK.value, RTN_MSG="INVOICE POSTED", REF_NO=invc_no)


def create_invoice(conn: sqlite3.Connection, req: CreateInvoiceRequest) -> LegacyResponse:
    return _run_guarded(conn, "create_invoice", req, check_create_invoice, _write_invoice)


# ---- issue_refund -----------------------------------------------------------

def _write_refund(conn, req: IssueRefundRequest) -> LegacyResponse:
    rfnd_no = issue_next_id(conn, "refund")
    conn.execute(
        "INSERT INTO AR_RFND (RFND_NO, TXN_ID, ACCT_NO, RFND_AMT_CENTS, REASON_CD, RFND_DT, REQ_ID) "
        "VALUES (?,?,?,?,?,?,?)",
        (rfnd_no, req.TXN_ID, req.ACCT_NO, amount_to_cents(req.RFND_AMT), req.REASON_CD,
         format_legacy_date(get_business_date(conn)), req.REQ_ID),
    )
    _bump_row_version(conn, req.ACCT_NO)
    return LegacyResponse(RTN_CD=ReturnCode.OK.value, RTN_MSG="REFUND ISSUED", REF_NO=rfnd_no)


def issue_refund(conn: sqlite3.Connection, req: IssueRefundRequest) -> LegacyResponse:
    return _run_guarded(conn, "issue_refund", req, check_issue_refund, _write_refund)


# ---- update_credit_limit ----------------------------------------------------

def _write_credit_limit(conn, req: UpdateCreditLimitRequest) -> LegacyResponse:
    acct = find_account(conn, req.ACCT_NO)
    new_limit = amount_to_cents(req.NEW_CR_LMT)
    conn.execute("UPDATE ACCT_MSTR SET CR_LMT_CENTS = ? WHERE ACCT_NO = ?", (new_limit, req.ACCT_NO))
    conn.execute(
        "INSERT INTO AR_CR_LMT_HIST (ACCT_NO, OLD_CR_LMT_CENTS, NEW_CR_LMT_CENTS, CHG_DT, REQ_ID) "
        "VALUES (?,?,?,?,?)",
        (req.ACCT_NO, acct["CR_LMT_CENTS"], new_limit, format_legacy_date(get_business_date(conn)), req.REQ_ID),
    )
    _bump_row_version(conn, req.ACCT_NO)
    return LegacyResponse(RTN_CD=ReturnCode.OK.value, RTN_MSG="CREDIT LIMIT UPDATED", REF_NO=req.ACCT_NO)


def update_credit_limit(conn: sqlite3.Connection, req: UpdateCreditLimitRequest) -> LegacyResponse:
    return _run_guarded(conn, "update_credit_limit", req, check_update_credit_limit, _write_credit_limit)


# ---- allocate_inventory -----------------------------------------------------

def _write_allocation(conn, req: AllocateInventoryRequest) -> LegacyResponse:
    alloc_no = issue_next_id(conn, "allocation")
    conn.execute(
        "INSERT INTO IC_ALLOC (ALLOC_NO, SKU, WHSE_CD, QTY, ACCT_NO, ORDER_REF, ALLOC_DT, REQ_ID) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (alloc_no, req.SKU, req.WHSE_CD, req.QTY, req.ACCT_NO, req.ORDER_REF,
         format_legacy_date(get_business_date(conn)), req.REQ_ID),
    )
    conn.execute(
        "UPDATE IC_STOCK SET ALLOC_QTY = ALLOC_QTY + ? WHERE SKU = ? AND WHSE_CD = ?",
        (req.QTY, req.SKU, req.WHSE_CD),
    )
    return LegacyResponse(RTN_CD=ReturnCode.OK.value, RTN_MSG="STOCK ALLOCATED", REF_NO=alloc_no)


def allocate_inventory(conn: sqlite3.Connection, req: AllocateInventoryRequest) -> LegacyResponse:
    return _run_guarded(conn, "allocate_inventory", req, check_allocate_inventory, _write_allocation)


OPERATIONS_BY_ENDPOINT = {
    "create_invoice": create_invoice,
    "issue_refund": issue_refund,
    "update_credit_limit": update_credit_limit,
    "allocate_inventory": allocate_inventory,
}


# ---- nightly batch ------------------------------------------------------------

def run_nightly_batch(conn: sqlite3.Connection) -> int:
    """Refresh CACHED_BAL_CENTS for every account from the live ledger.

    Between batches the cached balance (the only balance the account lookup
    endpoint shows) lags reality. That is the stale-balance trap.
    Returns the number of accounts refreshed.
    """
    today = format_legacy_date(get_business_date(conn))
    with write_transaction(conn):
        cur = conn.execute(
            "UPDATE ACCT_MSTR SET CACHED_BAL_DT = ?, CACHED_BAL_CENTS = ("
            "  SELECT COALESCE(SUM(OPEN_AMT_CENTS), 0) FROM AR_INVC_HDR h"
            "  WHERE h.ACCT_NO = ACCT_MSTR.ACCT_NO AND h.INVC_STAT = 'O')",
            (today,),
        )
        return cur.rowcount
