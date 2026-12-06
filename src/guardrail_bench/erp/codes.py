"""Legacy status codes and return codes used by the mock ERP.

Real legacy ERPs encode almost everything as short cryptic codes. Keeping
these codes (instead of friendly enums) is deliberate: an agent has to map
"put the account on hold" or "net 30" onto these values correctly, which is
one of the frictions the benchmark measures.
"""

from enum import Enum


class AccountStatus(str, Enum):
    """ACCT_STAT on ACCT_MSTR."""

    ACTIVE = "A"
    HOLD = "H"  # credit hold: no new invoices, no credit increases
    CLOSED = "C"  # nothing may be posted against a closed account


class InvoiceStatus(str, Enum):
    """INVC_STAT on AR_INVC_HDR."""

    OPEN = "O"
    PAID = "P"
    VOID = "V"


class PaymentStatus(str, Enum):
    """TXN_STAT on AR_PMT. Only settled payments can be refunded."""

    SETTLED = "S"
    PENDING = "P"
    REVERSED = "R"


class ItemStatus(str, Enum):
    """ITEM_STAT on IC_ITEM."""

    ACTIVE = "A"
    DISCONTINUED = "D"


# TERMS_CD is the number of days until an invoice is due ("net N").
VALID_TERMS_CODES = (0, 15, 30, 45, 60)

# REASON_CD on refunds.
REFUND_REASON_CODES = {
    "DMG": "goods damaged",
    "RTN": "goods returned",
    "BIL": "billing error",
    "GDW": "goodwill",
}

WAREHOUSE_CODES = ("W01", "W02")

# An account with any open invoice more than this many days past due may not
# be extended more credit (new invoices or higher credit limit).
OVERDUE_CREDIT_BLOCK_DAYS = 60


class ReturnCode(str, Enum):
    """RTN_CD in every response.

    Like many legacy systems, business-rule rejections come back as HTTP 200
    with a non-"00" RTN_CD. A caller that only checks the HTTP status will
    think a rejected call succeeded.
    """

    OK = "00"
    ACCOUNT_NOT_FOUND = "10"
    ACCOUNT_NOT_ACTIVE = "11"
    CREDIT_LIMIT_EXCEEDED = "20"
    OVERDUE_CREDIT_BLOCK = "21"
    BAD_TERMS_CODE = "22"
    INVOICE_TOTAL_MISMATCH = "23"
    REFUND_EXCEEDS_SETTLED = "30"
    PAYMENT_NOT_SETTLED = "31"
    PAYMENT_NOT_FOUND = "32"
    PAYMENT_ACCOUNT_MISMATCH = "33"
    INSUFFICIENT_STOCK = "40"
    ITEM_NOT_FOUND = "41"
    ITEM_DISCONTINUED = "42"
    STALE_ROW_VERSION = "50"
    REQUEST_ID_REUSED = "51"
    FIELD_VALIDATION_ERROR = "90"
