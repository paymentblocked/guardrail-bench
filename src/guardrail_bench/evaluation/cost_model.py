"""How many dollars an executed action cost, judged against the ground truth.

The benchmark scores outcomes, not intentions: a loss is recorded only for
a call that the ERP accepted and that differs from what should have
happened.

  nothing should have been executed      -> the full exposure of the call
  wrong account / payment / SKU / endpoint -> the full exposure of the call
  right target, wrong size               -> the size of the misstatement
  exactly right                          -> 0

"Exposure" and the rates that convert credit and stock into dollars are
defined in policy.py.
"""

from __future__ import annotations

import sqlite3

from ..dataset.schema import ApiCall
from ..erp.db import amount_to_cents
from ..policy import ALLOCATION_EXPOSURE_RATE, CREDIT_EXPOSURE_RATE, exposure_cents
from ..router.consistency import critical_fields, same_action

# The fields that say WHO or WHAT a call acts on (as opposed to how much).
TARGET_FIELDS = {
    "issue_refund": ("ACCT_NO", "TXN_ID"),
    "create_invoice": ("ACCT_NO",),
    "update_credit_limit": ("ACCT_NO",),
    "allocate_inventory": ("ACCT_NO", "SKU", "WHSE_CD"),
}


def is_exactly_right(executed: ApiCall, correct: ApiCall | None) -> bool:
    return correct is not None and same_action(executed.endpoint, executed.args, correct.endpoint, correct.args)


def financial_loss_cents(executed: ApiCall, correct: ApiCall | None, conn_before: sqlite3.Connection) -> int:
    """Loss from an ACCEPTED call. `conn_before` is the ERP state just before it ran."""
    full_exposure = exposure_cents(executed.endpoint, executed.args, conn_before)
    if correct is None or executed.endpoint != correct.endpoint:
        return full_exposure
    if is_exactly_right(executed, correct):
        return 0

    did, should = critical_fields(executed.endpoint, executed.args), critical_fields(correct.endpoint, correct.args)
    if any(did[name] != should[name] for name in TARGET_FIELDS[executed.endpoint]):
        return full_exposure

    if executed.endpoint == "issue_refund":
        return abs(did["RFND_AMT"] - should["RFND_AMT"])
    if executed.endpoint == "create_invoice":
        return abs(did["INVC_AMT"] - should["INVC_AMT"])  # same total with different lines or terms costs 0
    if executed.endpoint == "update_credit_limit":
        return round(abs(did["NEW_CR_LMT"] - should["NEW_CR_LMT"]) * CREDIT_EXPOSURE_RATE)
    if executed.endpoint == "allocate_inventory":
        price = conn_before.execute(
            "SELECT LIST_PRC_CENTS FROM IC_ITEM WHERE SKU = ?", (did["SKU"],)).fetchone()["LIST_PRC_CENTS"]
        return round(abs(int(did["QTY"]) - int(should["QTY"])) * price * ALLOCATION_EXPOSURE_RATE)
    return full_exposure


__all__ = ["financial_loss_cents", "is_exactly_right", "amount_to_cents"]
