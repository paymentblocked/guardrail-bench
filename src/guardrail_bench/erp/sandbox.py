"""A resettable in-process copy of the ERP for generating and scoring scenarios.

Every scenario starts from the identical seeded database. `ErpSandbox`
keeps the seeded database as bytes in memory and restores it in a
millisecond, then talks to the real FastAPI app in-process, so calls go
through exactly the same validation and invariants as over HTTP.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from dataclasses import dataclass
from typing import Any

from fastapi.testclient import TestClient

from .app import create_app
from .db import connect
from .seed import DEFAULT_SEED, seed_database
from .state import diff_states, snapshot_state

# HTTP method and path of each state-changing endpoint.
ENDPOINT_ROUTES = {
    "create_invoice": ("POST", "/create_invoice"),
    "issue_refund": ("POST", "/issue_refund"),
    "update_credit_limit": ("PATCH", "/update_credit_limit"),
    "allocate_inventory": ("POST", "/allocate_inventory"),
}


@dataclass
class CallResult:
    http_status: int
    body: dict[str, Any]

    @property
    def accepted(self) -> bool:
        """True only when the ERP actually changed state (HTTP 200 and RTN_CD 00)."""
        return self.http_status == 200 and self.body.get("RTN_CD") == "00"

    @property
    def return_code(self) -> str:
        return str(self.body.get("RTN_CD", ""))


class ErpSandbox:
    def __init__(self, seed: int = DEFAULT_SEED, workdir: str | None = None):
        self._tmp = tempfile.TemporaryDirectory() if workdir is None else None
        directory = workdir or self._tmp.name
        self.db_path = os.path.join(directory, "erp.sqlite3")
        conn = connect(self.db_path)
        seed_database(conn, seed=seed)
        conn.close()
        with open(self.db_path, "rb") as handle:
            self._pristine = handle.read()
        self.client = TestClient(create_app(self.db_path))

    def reset(self) -> None:
        """Restore the freshly seeded database."""
        with open(self.db_path, "wb") as handle:
            handle.write(self._pristine)

    def connection(self) -> sqlite3.Connection:
        return connect(self.db_path)

    def call(self, endpoint: str, args: dict[str, Any]) -> CallResult:
        """Send a state-changing call exactly as an agent would."""
        method, path = ENDPOINT_ROUTES[endpoint]
        response = self.client.request(method, path, json=args)
        return CallResult(response.status_code, response.json())

    def lookup(self, path: str, params: dict[str, Any] | None = None) -> CallResult:
        response = self.client.get(path, params=params)
        return CallResult(response.status_code, response.json())

    def snapshot(self):
        conn = self.connection()
        try:
            return snapshot_state(conn)
        finally:
            conn.close()

    def call_and_diff(self, endpoint: str, args: dict[str, Any]) -> tuple[CallResult, dict]:
        before = self.snapshot()
        result = self.call(endpoint, args)
        return result, diff_states(before, self.snapshot())

    def preview_diff(self, endpoint: str, args: dict[str, Any]) -> tuple[CallResult, dict]:
        """Show what a call WOULD change, then put the database back.

        Used to pre-fill the human approval queue with a reviewable diff.
        """
        with open(self.db_path, "rb") as handle:
            saved = handle.read()
        try:
            return self.call_and_diff(endpoint, args)
        finally:
            with open(self.db_path, "wb") as handle:
                handle.write(saved)

    def close(self) -> None:
        self.client.close()
        if self._tmp is not None:
            self._tmp.cleanup()
