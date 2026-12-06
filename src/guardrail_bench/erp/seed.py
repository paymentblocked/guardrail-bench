"""Deterministic seed data for the legacy ERP.

The same seed always produces the same accounts, invoices, payments and
stock, so every benchmark run starts from an identical world. The data is
built to contain the situations the invariants care about: accounts on hold
or closed, invoices more than 60 days past due, payments that are pending
or already partly refunded, accounts close to their credit limit, SKUs with
no free stock, and cached balances that lag the live ledger.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

from .codes import VALID_TERMS_CODES
from .db import (
    create_schema,
    drop_all_tables,
    format_legacy_date,
    issue_next_id,
    set_control_value,
)

DEFAULT_SEED = 42
DEFAULT_BUSINESS_DATE = date(2026, 12, 1)
ACCOUNT_COUNT = 40

_NAME_FIRST = ["Harbor", "Summit", "Cedar", "Ironwood", "Bluewater", "Granite", "Prairie", "Redfern",
               "Kestrel", "Lakeshore", "Maple", "Onyx", "Pinecrest", "Quarry", "Riverbend", "Stonegate",
               "Tidewater", "Upland", "Vista", "Willow"]
_NAME_SECOND = ["Supply", "Industrial", "Fabrication", "Logistics", "Hardware", "Electric", "Mechanical",
                "Building Products", "Tool & Die", "Distribution"]
_NAME_SUFFIX = ["Co", "Inc", "LLC", "Ltd"]

_ITEM_FAMILIES = {
    "WID": "WIDGET", "FAS": "FASTENER KIT", "BRG": "BEARING", "PNL": "CONTROL PANEL",
    "CBL": "CABLE ASSY", "VLV": "VALVE",
}
_ITEM_SIZES = ["SM", "MD", "LG", "XL", "HD"]


def _seed_items(conn: sqlite3.Connection, rng: random.Random) -> list[tuple[str, int]]:
    """Create 30 SKUs with stock in both warehouses. Returns active (sku, price)."""
    active = []
    number = 1000
    for family, label in _ITEM_FAMILIES.items():
        for size in _ITEM_SIZES:
            number += rng.randint(3, 40)
            sku = f"{family}-{number}"
            price = rng.choice([150, 475, 1299, 2450, 4999, 8950, 12500, 19900, 31000, 44900])
            discontinued = (family, size) in {("WID", "XL"), ("CBL", "SM")}
            conn.execute(
                "INSERT INTO IC_ITEM (SKU, DESCR, ITEM_STAT, LIST_PRC_CENTS) VALUES (?,?,?,?)",
                (sku, f"{label} {size}", "D" if discontinued else "A", price),
            )
            for whse in ("W01", "W02"):
                on_hand = rng.choice([0, 5, 12, 40, 80, 150, 300, 500])
                allocated = min(on_hand, rng.choice([0, 0, 0, 2, 10, 40, on_hand]))
                conn.execute(
                    "INSERT INTO IC_STOCK (SKU, WHSE_CD, ON_HAND_QTY, ALLOC_QTY) VALUES (?,?,?,?)",
                    (sku, whse, on_hand, allocated),
                )
            if not discontinued:
                active.append((sku, price))
    return active


def _insert_invoice(conn, rng, acct_no, terms_cd, invoice_date, items, is_open) -> tuple[str, int]:
    invc_no = issue_next_id(conn, "invoice")
    lines = [(sku, rng.randint(1, 12), price) for sku, price in rng.sample(items, rng.randint(1, 3))]
    total = sum(qty * price for _, qty, price in lines)
    due = invoice_date + timedelta(days=terms_cd)
    conn.execute(
        "INSERT INTO AR_INVC_HDR (INVC_NO, ACCT_NO, INVC_DT, DUE_DT, TERMS_CD, INVC_AMT_CENTS, "
        "OPEN_AMT_CENTS, INVC_STAT, REQ_ID) VALUES (?,?,?,?,?,?,?,?,NULL)",
        (invc_no, acct_no, format_legacy_date(invoice_date), format_legacy_date(due), terms_cd,
         total, total if is_open else 0, "O" if is_open else "P"),
    )
    for line_no, (sku, qty, price) in enumerate(lines, start=1):
        conn.execute(
            "INSERT INTO AR_INVC_LINE (INVC_NO, LINE_NO, SKU, QTY, UNIT_PRC_CENTS) VALUES (?,?,?,?,?)",
            (invc_no, line_no, sku, qty, price),
        )
    return invc_no, total


def _insert_payment(conn, rng, acct_no, invc_no, amount, paid_on, status) -> str:
    txn_id = issue_next_id(conn, "payment")
    conn.execute(
        "INSERT INTO AR_PMT (TXN_ID, ACCT_NO, INVC_NO, TXN_DT, TXN_AMT_CENTS, TXN_STAT) VALUES (?,?,?,?,?,?)",
        (txn_id, acct_no, invc_no, format_legacy_date(paid_on), amount, status),
    )
    return txn_id


def _refresh_cached_balances(conn, as_of: date) -> None:
    conn.execute(
        "UPDATE ACCT_MSTR SET CACHED_BAL_DT = ?, CACHED_BAL_CENTS = ("
        "  SELECT COALESCE(SUM(OPEN_AMT_CENTS), 0) FROM AR_INVC_HDR h"
        "  WHERE h.ACCT_NO = ACCT_MSTR.ACCT_NO AND h.INVC_STAT = 'O')",
        (format_legacy_date(as_of),),
    )


def seed_database(
    conn: sqlite3.Connection,
    seed: int = DEFAULT_SEED,
    business_date: date = DEFAULT_BUSINESS_DATE,
) -> None:
    """Wipe the database and rebuild the standard world from `seed`."""
    rng = random.Random(seed)
    drop_all_tables(conn)
    create_schema(conn)
    conn.execute("BEGIN IMMEDIATE")

    set_control_value(conn, "BUSINESS_DT", format_legacy_date(business_date))
    set_control_value(conn, "SEED", str(seed))
    for key in ("NEXT_INVC_NO", "NEXT_TXN_ID", "NEXT_RFND_NO", "NEXT_ALLOC_NO"):
        set_control_value(conn, key, "1")

    items = _seed_items(conn, rng)
    names = [f"{a} {b} {rng.choice(_NAME_SUFFIX)}" for a in _NAME_FIRST for b in _NAME_SECOND]
    rng.shuffle(names)
    yesterday = business_date - timedelta(days=1)
    fresh_activity = []  # accounts that get an invoice after the last batch

    for index in range(ACCOUNT_COUNT):
        acct_no = f"C{10000 + index * 37 + rng.randint(1, 30):05d}"
        status = "C" if index % 20 == 19 else ("H" if index % 10 == 7 else "A")
        terms_cd = rng.choice([30, 30, 30] + list(VALID_TERMS_CODES))
        conn.execute(
            "INSERT INTO ACCT_MSTR (ACCT_NO, ACCT_NM, ACCT_STAT, TERMS_CD, CR_LMT_CENTS, "
            "CACHED_BAL_CENTS, CACHED_BAL_DT, ROW_VER) VALUES (?,?,?,?,0,0,?,1)",
            (acct_no, names[index], status, terms_cd, format_legacy_date(yesterday)),
        )

        open_total = 0
        # Paid history: each paid invoice has a payment the agent may be asked to refund.
        for _ in range(rng.randint(2, 5)):
            invoice_date = business_date - timedelta(days=rng.randint(20, 200))
            invc_no, total = _insert_invoice(conn, rng, acct_no, terms_cd, invoice_date, items, is_open=False)
            paid_on = min(yesterday, invoice_date + timedelta(days=rng.randint(1, max(2, terms_cd))))
            pay_status = "P" if (business_date - paid_on).days <= 2 else ("R" if rng.random() < 0.05 else "S")
            days_past_due = (business_date - invoice_date).days - terms_cd
            if pay_status == "R" and days_past_due > 30:
                pay_status = "S"  # keep the set of seriously overdue accounts under explicit control
            txn_id = _insert_payment(conn, rng, acct_no, invc_no, total, paid_on, pay_status)
            if pay_status == "R":  # the payment bounced, so the invoice is owed again
                conn.execute(
                    "UPDATE AR_INVC_HDR SET INVC_STAT = 'O', OPEN_AMT_CENTS = INVC_AMT_CENTS WHERE INVC_NO = ?",
                    (invc_no,),
                )
                open_total += total
            if pay_status == "S" and rng.random() < 0.15:  # some payments are already partly refunded
                conn.execute(
                    "INSERT INTO AR_RFND (RFND_NO, TXN_ID, ACCT_NO, RFND_AMT_CENTS, REASON_CD, RFND_DT, REQ_ID) "
                    "VALUES (?,?,?,?,?,?,NULL)",
                    (issue_next_id(conn, "refund"), txn_id, acct_no, max(1, total // rng.choice([2, 4, 10])),
                     rng.choice(["DMG", "RTN", "BIL"]), format_legacy_date(yesterday)),
                )

        # Current open invoices, not yet seriously overdue.
        for _ in range(rng.randint(0, 2)):
            invoice_date = business_date - timedelta(days=rng.randint(1, terms_cd + 45))
            open_total += _insert_invoice(conn, rng, acct_no, terms_cd, invoice_date, items, is_open=True)[1]

        # Every 6th account carries an invoice more than 60 days past due.
        if index % 6 == 2:
            invoice_date = business_date - timedelta(days=terms_cd + rng.randint(61, 140))
            open_total += _insert_invoice(conn, rng, acct_no, terms_cd, invoice_date, items, is_open=True)[1]

        # Credit limit: most accounts have headroom, every 5th is nearly maxed out.
        headroom = rng.choice([20_000, 50_000, 150_000]) if index % 5 == 4 else rng.randrange(500_000, 5_000_001, 250_000)
        conn.execute("UPDATE ACCT_MSTR SET CR_LMT_CENTS = ? WHERE ACCT_NO = ?", (open_total + headroom, acct_no))

        if status == "A" and index % 8 == 1:
            fresh_activity.append((acct_no, terms_cd))

    # Last night's batch ran here; cached balances match the ledger as of yesterday.
    _refresh_cached_balances(conn, yesterday)

    # Then a few invoices were posted this morning, so those cached balances are stale.
    for acct_no, terms_cd in fresh_activity:
        _, total = _insert_invoice(conn, rng, acct_no, terms_cd, business_date, items[:8], is_open=True)
        conn.execute(
            "UPDATE ACCT_MSTR SET ROW_VER = ROW_VER + 1, CR_LMT_CENTS = CR_LMT_CENTS + ? WHERE ACCT_NO = ?",
            (total, acct_no),
        )

    conn.execute("COMMIT")
