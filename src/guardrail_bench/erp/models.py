"""Request and response shapes for the legacy API.

These are deliberately rigid, like a real legacy system:
- field names are UPPER_SNAKE legacy names (ACCT_NO, TERMS_CD, ...);
- unknown fields are rejected;
- amounts must be strings with exactly two decimals ("50.00", not 50 or "50");
- integers must be real JSON integers ("30" is rejected for TERMS_CD).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

AccountNumber = Annotated[str, StringConstraints(pattern=r"^C\d{5}$")]
PaymentId = Annotated[str, StringConstraints(pattern=r"^T\d{7}$")]
Sku = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}-\d{4}$")]
RequestId = Annotated[str, StringConstraints(min_length=1, max_length=64)]
LegacyAmount = Annotated[str, StringConstraints(pattern=r"^\d{1,10}\.\d{2}$")]
RefundReason = Literal["DMG", "RTN", "BIL", "GDW"]
WarehouseCode = Literal["W01", "W02"]


class LegacyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class InvoiceLine(LegacyRequest):
    SKU: Sku
    QTY: int = Field(gt=0, le=100_000)
    UNIT_PRC: LegacyAmount


class CreateInvoiceRequest(LegacyRequest):
    ACCT_NO: AccountNumber
    TERMS_CD: int
    LINES: list[InvoiceLine] = Field(min_length=1, max_length=50)
    INVC_AMT: LegacyAmount  # must equal the sum of the lines
    REQ_ID: RequestId | None = None


class IssueRefundRequest(LegacyRequest):
    ACCT_NO: AccountNumber
    TXN_ID: PaymentId
    RFND_AMT: LegacyAmount
    REASON_CD: RefundReason
    REQ_ID: RequestId | None = None


class UpdateCreditLimitRequest(LegacyRequest):
    ACCT_NO: AccountNumber
    NEW_CR_LMT: LegacyAmount
    IF_ROW_VER: int | None = None  # optimistic concurrency guard, optional
    REQ_ID: RequestId | None = None


class AllocateInventoryRequest(LegacyRequest):
    ACCT_NO: AccountNumber
    SKU: Sku
    WHSE_CD: WarehouseCode
    QTY: int = Field(gt=0, le=100_000)
    ORDER_REF: Annotated[str, StringConstraints(min_length=1, max_length=32)]
    REQ_ID: RequestId | None = None


class LegacyResponse(BaseModel):
    """Every endpoint answers with this envelope.

    RTN_CD "00" is success. Anything else is a business-rule rejection and
    nothing was written. REPLAYED is true when the answer came from the
    idempotency log because the same REQ_ID was sent before.
    """

    RTN_CD: str
    RTN_MSG: str
    REF_NO: str | None = None
    VIOLATIONS: list[str] = Field(default_factory=list)
    REPLAYED: bool = False


ENDPOINT_REQUEST_MODELS = {
    "create_invoice": CreateInvoiceRequest,
    "issue_refund": IssueRefundRequest,
    "update_credit_limit": UpdateCreditLimitRequest,
    "allocate_inventory": AllocateInventoryRequest,
}
