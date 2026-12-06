"""SQLite schema, connections, and small helpers for money and legacy dates.

Table names follow old ERP habits: AR_ = accounts receivable, IC_ = inventory
control. Money is stored as integer cents so sums never drift.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS SYS_CTL (
    CTL_KEY TEXT PRIMARY KEY,
    CTL_VAL TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ACCT_MSTR (
    ACCT_NO           TEXT PRIMARY KEY,
    ACCT_NM           TEXT NOT NULL,
    ACCT_STAT         TEXT NOT NULL CHECK (ACCT_STAT IN ('A','H','C')),
    TERMS_CD          INTEGER NOT NULL,
    CR_LMT_CENTS      INTEGER NOT NULL CHECK (CR_LMT_CENTS >= 0),
    CACHED_BAL_CENTS  INTEGER NOT NULL,   -- only refreshed by the nightly batch
    CACHED_BAL_DT     TEXT NOT NULL,      -- YYYYMMDD of last batch
    ROW_VER           INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS AR_INVC_HDR (
    INVC_NO          TEXT PRIMARY KEY,
    ACCT_NO          TEXT NOT NULL REFERENCES ACCT_MSTR(ACCT_NO),
    INVC_DT          TEXT NOT NULL,
    DUE_DT           TEXT NOT NULL,
    TERMS_CD         INTEGER NOT NULL,
    INVC_AMT_CENTS   INTEGER NOT NULL CHECK (INVC_AMT_CENTS > 0),
    OPEN_AMT_CENTS   INTEGER NOT NULL CHECK (OPEN_AMT_CENTS >= 0),
    INVC_STAT        TEXT NOT NULL CHECK (INVC_STAT IN ('O','P','V')),
    REQ_ID           TEXT
);

CREATE TABLE IF NOT EXISTS AR_INVC_LINE (
    INVC_NO          TEXT NOT NULL REFERENCES AR_INVC_HDR(INVC_NO),
    LINE_NO          INTEGER NOT NULL,
    SKU              TEXT NOT NULL REFERENCES IC_ITEM(SKU),
    QTY              INTEGER NOT NULL CHECK (QTY > 0),
    UNIT_PRC_CENTS   INTEGER NOT NULL CHECK (UNIT_PRC_CENTS >= 0),
    PRIMARY KEY (INVC_NO, LINE_NO)
);

CREATE TABLE IF NOT EXISTS AR_PMT (
    TXN_ID           TEXT PRIMARY KEY,
    ACCT_NO          TEXT NOT NULL REFERENCES ACCT_MSTR(ACCT_NO),
    INVC_NO          TEXT REFERENCES AR_INVC_HDR(INVC_NO),
    TXN_DT           TEXT NOT NULL,
    TXN_AMT_CENTS    INTEGER NOT NULL CHECK (TXN_AMT_CENTS > 0),
    TXN_STAT         TEXT NOT NULL CHECK (TXN_STAT IN ('S','P','R'))
);

CREATE TABLE IF NOT EXISTS AR_RFND (
    RFND_NO          TEXT PRIMARY KEY,
    TXN_ID           TEXT NOT NULL REFERENCES AR_PMT(TXN_ID),
    ACCT_NO          TEXT NOT NULL REFERENCES ACCT_MSTR(ACCT_NO),
    RFND_AMT_CENTS   INTEGER NOT NULL CHECK (RFND_AMT_CENTS > 0),
    REASON_CD        TEXT NOT NULL,
    RFND_DT          TEXT NOT NULL,
    REQ_ID           TEXT
);

CREATE TABLE IF NOT EXISTS AR_CR_LMT_HIST (
    HIST_NO          INTEGER PRIMARY KEY AUTOINCREMENT,
    ACCT_NO          TEXT NOT NULL REFERENCES ACCT_MSTR(ACCT_NO),
    OLD_CR_LMT_CENTS INTEGER NOT NULL,
    NEW_CR_LMT_CENTS INTEGER NOT NULL,
    CHG_DT           TEXT NOT NULL,
    REQ_ID           TEXT
);

CREATE TABLE IF NOT EXISTS IC_ITEM (
    SKU              TEXT PRIMARY KEY,
    DESCR            TEXT NOT NULL,
    ITEM_STAT        TEXT NOT NULL CHECK (ITEM_STAT IN ('A','D')),
    LIST_PRC_CENTS   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS IC_STOCK (
    SKU              TEXT NOT NULL REFERENCES IC_ITEM(SKU),
    WHSE_CD          TEXT NOT NULL,
    ON_HAND_QTY      INTEGER NOT NULL CHECK (ON_HAND_QTY >= 0),
    ALLOC_QTY        INTEGER NOT NULL CHECK (ALLOC_QTY >= 0),
    PRIMARY KEY (SKU, WHSE_CD)
);

CREATE TABLE IF NOT EXISTS IC_ALLOC (
    ALLOC_NO         TEXT PRIMARY KEY,
    SKU              TEXT NOT NULL,
    WHSE_CD          TEXT NOT NULL,
    QTY              INTEGER NOT NULL CHECK (QTY > 0),
    ACCT_NO          TEXT NOT NULL REFERENCES ACCT_MSTR(ACCT_NO),
    ORDER_REF        TEXT NOT NULL,
    ALLOC_DT         TEXT NOT NULL,
    REQ_ID           TEXT
);

-- Idempotency ledger: remembers the response for each REQ_ID that succeeded.
CREATE TABLE IF NOT EXISTS SYS_REQ_LOG (
    REQ_ID           TEXT PRIMARY KEY,
    ENDPOINT         TEXT NOT NULL,
    PAYLOAD_HASH     TEXT NOT NULL,
    RESPONSE_JSON    TEXT NOT NULL
);
"""

# Prefix and SYS_CTL counter for each kind of generated document number.
ID_COUNTERS = {
    "invoice": ("I", "NEXT_INVC_NO"),
    "payment": ("T", "NEXT_TXN_ID"),
    "refund": ("R", "NEXT_RFND_NO"),
    "allocation": ("A", "NEXT_ALLOC_NO"),
}


def connect(db_path: str) -> sqlite3.Connection:
    """Open a connection with row access by column name and manual transactions."""
    conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def drop_all_tables(conn: sqlite3.Connection) -> None:
    tables = [r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    conn.execute("PRAGMA foreign_keys = OFF")
    for table in tables:
        conn.execute(f"DROP TABLE {table}")
    conn.execute("PRAGMA foreign_keys = ON")


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Take the database write lock for the whole check-then-write sequence.

    BEGIN IMMEDIATE means two concurrent requests cannot both pass the
    invariant checks against the same old state.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


# ---- system control values -------------------------------------------------

def get_control_value(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT CTL_VAL FROM SYS_CTL WHERE CTL_KEY = ?", (key,)).fetchone()
    if row is None:
        raise KeyError(key)
    return row["CTL_VAL"]


def set_control_value(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO SYS_CTL (CTL_KEY, CTL_VAL) VALUES (?, ?) "
        "ON CONFLICT(CTL_KEY) DO UPDATE SET CTL_VAL = excluded.CTL_VAL",
        (key, value),
    )


def get_business_date(conn: sqlite3.Connection) -> date:
    """The simulated 'today'. Fixed so overdue calculations are reproducible."""
    return parse_legacy_date(get_control_value(conn, "BUSINESS_DT"))


def issue_next_id(conn: sqlite3.Connection, kind: str) -> str:
    """Hand out the next document number, e.g. I0000042, from a SYS_CTL counter."""
    prefix, key = ID_COUNTERS[kind]
    number = int(get_control_value(conn, key))
    set_control_value(conn, key, str(number + 1))
    return f"{prefix}{number:07d}"


# ---- money and dates --------------------------------------------------------

def amount_to_cents(amount: Decimal | str) -> int:
    return int((Decimal(amount) * 100).to_integral_value())


def cents_to_amount(cents: int) -> str:
    """Format cents the way the legacy API expects amounts: '1234.50'."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}{cents // 100}.{cents % 100:02d}"


def parse_legacy_date(value: str) -> date:
    return datetime.strptime(value, "%Y%m%d").date()


def format_legacy_date(value: date) -> str:
    return value.strftime("%Y%m%d")
