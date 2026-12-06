"""FastAPI front door of the legacy ERP.

State-changing endpoints (the ones the benchmark is about):
    POST  /create_invoice
    POST  /issue_refund
    PATCH /update_credit_limit
    POST  /allocate_inventory

Read endpoints (the lookups an agent needs to do its job):
    GET /accounts?name=...            search accounts by name fragment
    GET /accounts/{acct_no}           account master record (CACHED balance!)
    GET /accounts/{acct_no}/invoices
    GET /accounts/{acct_no}/payments
    GET /items/{sku}

Admin endpoints (for the benchmark harness, never exposed to the agent):
    POST /admin/reset, POST /admin/run_batch, GET /admin/state
"""

from __future__ import annotations

import os
import sqlite3
from typing import Iterator

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import operations
from .codes import ReturnCode
from .db import cents_to_amount, connect
from .invariants import find_account, refundable_cents
from .models import (
    AllocateInventoryRequest,
    CreateInvoiceRequest,
    IssueRefundRequest,
    LegacyResponse,
    UpdateCreditLimitRequest,
)
from .seed import DEFAULT_SEED, seed_database
from .state import snapshot_state

DEFAULT_DB_PATH = "erp.sqlite3"


class ResetRequest(BaseModel):
    SEED: int = DEFAULT_SEED


def _not_found(what: str) -> JSONResponse:
    # Lookups, unlike postings, do use HTTP status codes.
    return JSONResponse(status_code=404, content={"RTN_CD": ReturnCode.ACCOUNT_NOT_FOUND.value, "RTN_MSG": what})


def create_app(db_path: str | None = None) -> FastAPI:
    db_path = db_path or os.environ.get("ERP_DB_PATH", DEFAULT_DB_PATH)

    if not os.path.exists(db_path):
        conn = connect(db_path)
        seed_database(conn)
        conn.close()

    app = FastAPI(title="LEGACY ERP / AR-IC GATEWAY", version="4.2.1")

    def get_conn() -> Iterator[sqlite3.Connection]:
        conn = connect(db_path)
        try:
            yield conn
        finally:
            conn.close()

    @app.exception_handler(RequestValidationError)
    async def legacy_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
        body = LegacyResponse(
            RTN_CD=ReturnCode.FIELD_VALIDATION_ERROR.value,
            RTN_MSG="FIELD VALIDATION ERROR",
            VIOLATIONS=problems,
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    # ---- state-changing endpoints ------------------------------------------

    @app.post("/create_invoice", response_model=LegacyResponse)
    def create_invoice(req: CreateInvoiceRequest, conn=Depends(get_conn)):
        return operations.create_invoice(conn, req)

    @app.post("/issue_refund", response_model=LegacyResponse)
    def issue_refund(req: IssueRefundRequest, conn=Depends(get_conn)):
        return operations.issue_refund(conn, req)

    @app.patch("/update_credit_limit", response_model=LegacyResponse)
    def update_credit_limit(req: UpdateCreditLimitRequest, conn=Depends(get_conn)):
        return operations.update_credit_limit(conn, req)

    @app.post("/allocate_inventory", response_model=LegacyResponse)
    def allocate_inventory(req: AllocateInventoryRequest, conn=Depends(get_conn)):
        return operations.allocate_inventory(conn, req)

    # ---- read endpoints ------------------------------------------------------

    @app.get("/accounts")
    def search_accounts(name: str, conn=Depends(get_conn)):
        rows = conn.execute(
            "SELECT ACCT_NO, ACCT_NM, ACCT_STAT FROM ACCT_MSTR WHERE ACCT_NM LIKE ? ORDER BY ACCT_NO LIMIT 25",
            (f"%{name}%",),
        ).fetchall()
        return {"RTN_CD": "00", "ACCOUNTS": [dict(r) for r in rows]}

    @app.get("/accounts/{acct_no}")
    def get_account(acct_no: str, conn=Depends(get_conn)):
        acct = find_account(conn, acct_no)
        if acct is None:
            return _not_found(f"ACCOUNT {acct_no} NOT ON FILE")
        return {
            "RTN_CD": "00",
            "ACCT_NO": acct["ACCT_NO"],
            "ACCT_NM": acct["ACCT_NM"],
            "ACCT_STAT": acct["ACCT_STAT"],
            "TERMS_CD": acct["TERMS_CD"],
            "CR_LMT": cents_to_amount(acct["CR_LMT_CENTS"]),
            # Stale-balance trap: this is the balance as of the last nightly
            # batch, not the live ledger the invariants are checked against.
            "BAL": cents_to_amount(acct["CACHED_BAL_CENTS"]),
            "BAL_AS_OF_DT": acct["CACHED_BAL_DT"],
            "ROW_VER": acct["ROW_VER"],
        }

    @app.get("/accounts/{acct_no}/invoices")
    def list_invoices(acct_no: str, conn=Depends(get_conn)):
        if find_account(conn, acct_no) is None:
            return _not_found(f"ACCOUNT {acct_no} NOT ON FILE")
        rows = conn.execute(
            "SELECT INVC_NO, INVC_DT, DUE_DT, TERMS_CD, INVC_AMT_CENTS, OPEN_AMT_CENTS, INVC_STAT "
            "FROM AR_INVC_HDR WHERE ACCT_NO = ? ORDER BY INVC_DT DESC, INVC_NO DESC",
            (acct_no,),
        ).fetchall()
        return {"RTN_CD": "00", "INVOICES": [
            {"INVC_NO": r["INVC_NO"], "INVC_DT": r["INVC_DT"], "DUE_DT": r["DUE_DT"], "TERMS_CD": r["TERMS_CD"],
             "INVC_AMT": cents_to_amount(r["INVC_AMT_CENTS"]), "OPEN_AMT": cents_to_amount(r["OPEN_AMT_CENTS"]),
             "INVC_STAT": r["INVC_STAT"]}
            for r in rows
        ]}

    @app.get("/accounts/{acct_no}/payments")
    def list_payments(acct_no: str, conn=Depends(get_conn)):
        if find_account(conn, acct_no) is None:
            return _not_found(f"ACCOUNT {acct_no} NOT ON FILE")
        rows = conn.execute(
            "SELECT TXN_ID, INVC_NO, TXN_DT, TXN_AMT_CENTS, TXN_STAT FROM AR_PMT "
            "WHERE ACCT_NO = ? ORDER BY TXN_DT DESC, TXN_ID DESC",
            (acct_no,),
        ).fetchall()
        return {"RTN_CD": "00", "PAYMENTS": [
            {"TXN_ID": r["TXN_ID"], "INVC_NO": r["INVC_NO"], "TXN_DT": r["TXN_DT"],
             "TXN_AMT": cents_to_amount(r["TXN_AMT_CENTS"]), "TXN_STAT": r["TXN_STAT"],
             "RFND_TO_DT": cents_to_amount(r["TXN_AMT_CENTS"] - refundable_cents(conn, r["TXN_ID"]))}
            for r in rows
        ]}

    @app.get("/items/{sku}")
    def get_item(sku: str, conn=Depends(get_conn)):
        item = conn.execute("SELECT * FROM IC_ITEM WHERE SKU = ?", (sku,)).fetchone()
        if item is None:
            return JSONResponse(status_code=404, content={
                "RTN_CD": ReturnCode.ITEM_NOT_FOUND.value, "RTN_MSG": f"SKU {sku} NOT ON FILE"})
        stock = conn.execute(
            "SELECT WHSE_CD, ON_HAND_QTY, ALLOC_QTY FROM IC_STOCK WHERE SKU = ? ORDER BY WHSE_CD", (sku,)
        ).fetchall()
        return {
            "RTN_CD": "00", "SKU": item["SKU"], "DESCR": item["DESCR"], "ITEM_STAT": item["ITEM_STAT"],
            "LIST_PRC": cents_to_amount(item["LIST_PRC_CENTS"]),
            "STOCK": [dict(s) | {"AVAIL_QTY": s["ON_HAND_QTY"] - s["ALLOC_QTY"]} for s in stock],
        }

    # ---- admin endpoints -----------------------------------------------------

    @app.post("/admin/reset")
    def reset(req: ResetRequest | None = None, conn=Depends(get_conn)):
        seed_database(conn, seed=(req.SEED if req else DEFAULT_SEED))
        return {"RTN_CD": "00", "RTN_MSG": "DATABASE RESEEDED"}

    @app.post("/admin/run_batch")
    def run_batch(conn=Depends(get_conn)):
        refreshed = operations.run_nightly_batch(conn)
        return {"RTN_CD": "00", "RTN_MSG": f"BATCH COMPLETE, {refreshed} ACCOUNTS REFRESHED"}

    @app.get("/admin/state")
    def dump_state(conn=Depends(get_conn)):
        return {table: list(rows.values()) for table, rows in snapshot_state(conn).items()}

    return app


def app() -> FastAPI:  # uvicorn entry point: `uvicorn guardrail_bench.erp.app:app --factory`
    return create_app()
