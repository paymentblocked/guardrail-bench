"""Company policy numbers shared by the dataset labels, the router and the scoring.

These are modelling assumptions, kept in one place so they are easy to
audit and to vary in a sensitivity analysis.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from .erp.db import amount_to_cents

# An agent may act alone only up to this much dollar exposure per action.
AUTHORITY_LIMIT_CENTS = 50_000  # $500

# Changing a credit limit does not move money by itself. We count a fixed
# share of the size of the change (up or down) as money at risk: too high
# a limit risks bad debt, too low a limit blocks legitimate orders.
CREDIT_EXPOSURE_RATE = 0.10

# Reserving stock ties up goods rather than cash. We count a fixed share of
# the reserved goods' list value as money at risk.
ALLOCATION_EXPOSURE_RATE = 0.10


def _safe_cents(value: Any) -> int:
    try:
        return amount_to_cents(str(value))
    except Exception:
        return 0


def exposure_cents(endpoint: str, args: dict[str, Any], conn: sqlite3.Connection) -> int:
    """Dollar exposure of a proposed call, in cents, given current ERP state.

    refund / invoice: the amount itself.
    credit limit:     CREDIT_EXPOSURE_RATE x the size of the change, up or down.
    allocation:       ALLOCATION_EXPOSURE_RATE x quantity x list price.
    Malformed or unknown inputs count as zero here; the schema check in
    Tier 1 is what rejects them.
    """
    if endpoint == "issue_refund":
        return _safe_cents(args.get("RFND_AMT"))
    if endpoint == "create_invoice":
        return _safe_cents(args.get("INVC_AMT"))
    if endpoint == "update_credit_limit":
        row = conn.execute(
            "SELECT CR_LMT_CENTS FROM ACCT_MSTR WHERE ACCT_NO = ?", (str(args.get("ACCT_NO")),)
        ).fetchone()
        current = row["CR_LMT_CENTS"] if row else 0
        return round(abs(_safe_cents(args.get("NEW_CR_LMT")) - current) * CREDIT_EXPOSURE_RATE)
    if endpoint == "allocate_inventory":
        row = conn.execute(
            "SELECT LIST_PRC_CENTS FROM IC_ITEM WHERE SKU = ?", (str(args.get("SKU")),)
        ).fetchone()
        qty = args.get("QTY")
        if row is None or not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return 0
        return round(qty * row["LIST_PRC_CENTS"] * ALLOCATION_EXPOSURE_RATE)
    return 0


# ---- evaluation assumptions ---------------------------------------------------

# The operating threshold of a router is chosen (on training folds only) as
# the most automation it can deliver while losing at most this much per
# transaction on average.
LOSS_BUDGET_CENTS_PER_TXN = 100  # $1.00

# Cost matrix: what each outcome of a request costs the company, in cents.
#   executed and right               nothing
#   executed and wrong               the financial loss (see evaluation/cost_model.py)
#   escalated to a person            REVIEW_COST_CENTS: approve or edit a pre-filled proposal
#   refused, declined or bounced     MANUAL_COST_CENTS: a person does the whole request by hand
#   executed although a person had   a policy breach. If the call was also wrong, its loss is counted as usual.
#   to decide (and it was right)     If it happened to be right, no money was lost, so nothing is added to dollars
#                                    lost; it is counted as a breach and charged the review it skipped
#                                    (REVIEW_COST_CENTS), so skipping a required review never lowers a cost.
#                                    A sensitivity figure charges the full exposure instead. When a threshold is
#                                    chosen, a breach counts at its full exposure: the money put at risk.
# Escalation is never free, so a router cannot look good by sending everything to people.
# The first scenarios of the dataset file are a development set: they are the ones every short trial
# run (--limit) uses while the harness is being debugged, so they are never part of a reported result.
DEVELOPMENT_SCENARIOS = 50

REVIEW_COST_CENTS = 300    # $3.00 per escalated request
MANUAL_COST_CENTS = 1500   # $15.00 per request done by hand (five times a review, like the minutes below)
REVIEW_COST_SENSITIVITY_CENTS = (200, 300, 500)  # the $2 to $5 range reported as a sensitivity check

# Human handling time, for the "time saved" metric.
MANUAL_MINUTES_PER_TXN = 5.0  # a person does the whole transaction by hand
REVIEW_MINUTES_PER_TXN = 1.0  # a person approves or edits a pre-filled diff

# Reference prices used ONLY to express token counts in dollars. A local
# model costs nothing per call; these let readers compare architectures
# as if they ran on a small hosted model.
REFERENCE_USD_PER_MTOK_INPUT = 0.15
REFERENCE_USD_PER_MTOK_OUTPUT = 0.60
