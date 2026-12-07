"""Put several finished runs side by side: one row per model and method.

    python -m guardrail_bench.evaluation.compare runs/llama8b runs/llama70b runs/haiku55 runs/luna \
        --out runs/comparison

Reads each run's results.json and writes comparison.csv and comparison.md.
Nothing is recomputed here, so every number can be traced to the run it came from.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any

from .evaluate import MAIN_METHODS, METHOD_LABELS, SECONDARY_METHODS

COLUMNS = ["run", "model", "rollouts", "scenarios", "method", "automation_rate", "safe_automation_rate",
           "wrong_executions", "policy_breaches", "loss_per_1000_usd", "total_cost_per_request_usd",
           "escalation_rate", "agent_decline_rate"]
AGENT_COLUMNS = ["run", "model", "rollouts", "scenarios", "proposed_a_call", "exactly_right", "right_to_decline",
                 "verbalized_ece", "verbalized_auroc"]


def load_run(run_dir: str) -> dict[str, Any]:
    with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as handle:
        return json.load(handle)


def method_rows(run_dir: str, results: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per architecture, and per threshold-free baseline or variant, for one run."""
    provenance = results["provenance"]
    rows = []
    for method in MAIN_METHODS + [m for m in SECONDARY_METHODS if m in results["methods"]]:
        summary = results["methods"][method]
        row = {"run": os.path.basename(os.path.normpath(run_dir)), "model": provenance["agent"],
               "rollouts": provenance.get("rollout_mode", ""), "scenarios": summary["scenarios"],
               "method": METHOD_LABELS[method]}
        row.update({key: summary[key] for key in COLUMNS[5:]})
        rows.append(row)
    return rows


def agent_row(run_dir: str, results: dict[str, Any]) -> dict[str, Any]:
    """How good the agent's raw proposals were, before any guardrail."""
    provenance, agent = results["provenance"], results["agent"]
    raw = results.get("calibration", {}).get("verbalized_raw", {})
    return {"run": os.path.basename(os.path.normpath(run_dir)), "model": provenance["agent"],
            "rollouts": provenance.get("rollout_mode", ""), "scenarios": provenance["scenarios"],
            "proposed_a_call": agent["proposed_a_call"], "exactly_right": agent["exactly_right"],
            "right_to_decline": agent["right_to_decline"],
            "verbalized_ece": raw.get("ece"), "verbalized_auroc": raw.get("auroc")}


def _shown(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.3f}" if abs(value) < 10 else f"{value:,.0f}"
    return str(value)


def as_markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_shown(row[column]) for column in columns) + " |" for row in rows]
    return "\n".join(lines)


def write_comparison(run_dirs: list[str], out_dir: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    methods, agents, simulated = [], [], []
    for run_dir in run_dirs:
        results = load_run(run_dir)
        methods += method_rows(run_dir, results)
        agents.append(agent_row(run_dir, results))
        if results["provenance"].get("simulated"):
            simulated.append(run_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(methods)
    warning = (f"**SIMULATED runs included ({', '.join(simulated)}): their numbers are not findings.**\n\n"
               if simulated else "")
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as handle:
        handle.write("# Runs side by side\n\n" + warning + "## The agent before any guardrail\n\n"
                     + as_markdown_table(agents, AGENT_COLUMNS) + "\n\n## Each method on each model\n\n"
                     + as_markdown_table(methods, COLUMNS) + "\n")
    return methods, agents


def main() -> None:
    parser = argparse.ArgumentParser(description="Put several finished runs side by side.")
    parser.add_argument("runs", nargs="+", help="run folders, each holding a results.json")
    parser.add_argument("--out", default="runs/comparison", help="folder for comparison.csv and comparison.md")
    options = parser.parse_args()
    methods, _ = write_comparison(options.runs, options.out)
    print(f"{len(methods)} rows from {len(options.runs)} runs written to {options.out}/comparison.md and .csv")


if __name__ == "__main__":
    main()
