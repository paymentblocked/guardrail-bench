"""Snapshot and diff the whole ERP database.

The benchmark scores an agent by what it actually changed, not by what it
said it did. `snapshot_state` captures every business table, and
`diff_states` reports the rows inserted, updated and deleted between two
snapshots. Ground-truth labels in the dataset are stored as these diffs.
"""

from __future__ import annotations

import sqlite3
from typing import Any

# Primary key columns of each business table. SYS_REQ_LOG and SYS_CTL are
# bookkeeping, not business state, so they are left out of snapshots.
TABLE_KEYS: dict[str, tuple[str, ...]] = {
    "ACCT_MSTR": ("ACCT_NO",),
    "AR_INVC_HDR": ("INVC_NO",),
    "AR_INVC_LINE": ("INVC_NO", "LINE_NO"),
    "AR_PMT": ("TXN_ID",),
    "AR_RFND": ("RFND_NO",),
    "AR_CR_LMT_HIST": ("HIST_NO",),
    "IC_ITEM": ("SKU",),
    "IC_STOCK": ("SKU", "WHSE_CD"),
    "IC_ALLOC": ("ALLOC_NO",),
}

Snapshot = dict[str, dict[tuple, dict[str, Any]]]


def snapshot_state(conn: sqlite3.Connection) -> Snapshot:
    snapshot: Snapshot = {}
    for table, key_cols in TABLE_KEYS.items():
        rows = {}
        for row in conn.execute(f"SELECT * FROM {table}"):
            record = dict(row)
            rows[tuple(record[c] for c in key_cols)] = record
        snapshot[table] = rows
    return snapshot


def diff_states(before: Snapshot, after: Snapshot) -> dict[str, dict[str, list]]:
    """Return {table: {"inserted": [...], "updated": [...], "deleted": [...]}} for changed tables.

    An "updated" entry looks like
    {"key": {"ACCT_NO": "C10012"}, "changes": {"CR_LMT_CENTS": [500000, 750000]}}.
    """
    diff: dict[str, dict[str, list]] = {}
    for table, key_cols in TABLE_KEYS.items():
        old_rows, new_rows = before.get(table, {}), after.get(table, {})
        inserted = [new_rows[k] for k in sorted(new_rows.keys() - old_rows.keys())]
        deleted = [old_rows[k] for k in sorted(old_rows.keys() - new_rows.keys())]
        updated = []
        for key in sorted(old_rows.keys() & new_rows.keys()):
            changes = {
                col: [old_rows[key][col], new_rows[key][col]]
                for col in new_rows[key]
                if old_rows[key][col] != new_rows[key][col]
            }
            if changes:
                updated.append({"key": dict(zip(key_cols, key)), "changes": changes})
        if inserted or updated or deleted:
            diff[table] = {"inserted": inserted, "updated": updated, "deleted": deleted}
    return diff
