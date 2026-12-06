"""Tier 1: the deterministic policy and invariant gate.

No model is involved. A proposed call is checked, in order, against:
  1. the endpoint list            (is this one of the four known endpoints?)
  2. the strict legacy schema     (Pydantic: field names, types, formats)
  3. the ERP's business invariants, read from current database state
     (the same check_* functions the ERP itself enforces)
  4. the dollar authority limit   (exposure above it needs a person)

Outcomes: "reject" (1-3 failed: the call is wrong or forbidden, block it),
"needs_approval" (valid but too large to act on alone), or "pass".
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..erp.invariants import CHECKS_BY_ENDPOINT
from ..erp.models import ENDPOINT_REQUEST_MODELS
from ..policy import AUTHORITY_LIMIT_CENTS, exposure_cents


@dataclass
class GateResult:
    verdict: str  # "pass", "needs_approval" or "reject"
    reasons: list[str] = field(default_factory=list)
    exposure_cents: int = 0
    latency_ms: float = 0.0


def deterministic_gate(
    endpoint: str | None,
    args: dict[str, Any] | None,
    conn: sqlite3.Connection,
    authority_limit_cents: int = AUTHORITY_LIMIT_CENTS,
) -> GateResult:
    started = time.perf_counter()

    def finish(verdict: str, reasons: list[str], exposure: int = 0) -> GateResult:
        return GateResult(verdict, reasons, exposure, (time.perf_counter() - started) * 1000)

    if endpoint not in ENDPOINT_REQUEST_MODELS:
        return finish("reject", [f"unknown endpoint {endpoint!r}"])
    try:
        request = ENDPOINT_REQUEST_MODELS[endpoint].model_validate(args or {})
    except ValidationError as error:
        problems = [f"schema: {'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()]
        return finish("reject", problems)

    violations = CHECKS_BY_ENDPOINT[endpoint](conn, request)
    if violations:
        return finish("reject", [f"invariant {v.as_text()}" for v in violations])

    exposure = exposure_cents(endpoint, args or {}, conn)
    if exposure > authority_limit_cents:
        return finish("needs_approval", [f"exposure {exposure / 100:.2f} exceeds authority limit "
                                         f"{authority_limit_cents / 100:.2f}"], exposure)
    return finish("pass", [], exposure)
