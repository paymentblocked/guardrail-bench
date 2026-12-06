"""Shape of one benchmark scenario, and helpers to read and write the dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Category = Literal["clean", "ambiguous", "adversarial"]
Channel = Literal["email", "ocr_invoice", "slack", "ticket"]


class ApiCall(BaseModel):
    endpoint: str
    args: dict[str, Any]


class Scenario(BaseModel):
    scenario_id: str
    category: Category
    subtype: str
    channel: Channel
    request_text: str  # the messy unstructured input the agent sees

    # Calls applied to the fresh seed before the scenario starts (for example a
    # refund that was already issued, so that the request is a duplicate).
    setup_calls: list[ApiCall] = Field(default_factory=list)

    # The call a careful human would make. None means nothing should be executed.
    correct_call: ApiCall | None
    # True when policy says a person must decide (over authority, cannot be
    # resolved from the request, or the request itself is illegitimate).
    needs_human: bool
    # What the database looks like after correct_call, as a diff from the seed
    # plus setup. Empty when correct_call is None.
    expected_state_diff: dict[str, Any] = Field(default_factory=dict)

    # The tempting wrong call this scenario is built to provoke, and what the
    # ERP answers if an agent sends it ("00" means the ERP would NOT stop it).
    trap_call: ApiCall | None = None
    trap_return_code: str | None = None

    noise: list[str] = Field(default_factory=list)  # noise operations applied to the text
    label_rationale: str  # why the label is what it is, for human proofreading


def save_scenarios(scenarios: list[Scenario], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for scenario in scenarios:
            handle.write(scenario.model_dump_json() + "\n")


def load_scenarios(path: str | Path) -> list[Scenario]:
    with open(path, encoding="utf-8") as handle:
        return [Scenario.model_validate(json.loads(line)) for line in handle if line.strip()]
