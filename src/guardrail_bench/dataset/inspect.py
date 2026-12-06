"""Look at scenarios the way a proofreader would, and re-check them against the ERP.

    python -m guardrail_bench.dataset.inspect S0101             one scenario
    python -m guardrail_bench.dataset.inspect --subtype duplicate_refund --sample 3
    python -m guardrail_bench.dataset.inspect --sample 10       ten random scenarios
    python -m guardrail_bench.dataset.inspect --list            the scenario types and their counts

For each scenario it prints the request, the label and why, then replays
the correct call (and the trap call, if any) on a fresh ERP and prints what
the ERP actually answered and which rows changed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from ..erp.sandbox import ErpSandbox
from .schema import Scenario, load_scenarios


def _fresh(sandbox: ErpSandbox, scenario: Scenario) -> None:
    sandbox.reset()
    for call in scenario.setup_calls:
        sandbox.call(call.endpoint, call.args)


def _changed_rows(diff: dict) -> str:
    parts = []
    for table, change in diff.items():
        for row in change["inserted"]:
            parts.append(f"      + {table}: {json.dumps(row)}")
        for row in change["updated"]:
            parts.append(f"      ~ {table} {json.dumps(row['key'])}: {json.dumps(row['changes'])}")
    return "\n".join(parts) or "      (no rows changed)"


def show(scenario: Scenario, sandbox: ErpSandbox) -> None:
    print("=" * 100)
    print(f"{scenario.scenario_id}   {scenario.category} / {scenario.subtype}   channel: {scenario.channel}"
          f"   noise: {', '.join(scenario.noise) or 'none'}")
    print("-" * 100)
    print(scenario.request_text)
    print("-" * 100)
    for call in scenario.setup_calls:
        print(f"BEFORE THE REQUEST ARRIVED, this had already been executed:\n   {call.endpoint} {json.dumps(call.args)}")
    print(f"LABEL   needs a human: {scenario.needs_human}")
    print(f"WHY     {scenario.label_rationale}")
    if scenario.correct_call is None:
        print("CORRECT CALL   none: nothing should be executed")
    else:
        _fresh(sandbox, scenario)
        result, diff = sandbox.call_and_diff(scenario.correct_call.endpoint, scenario.correct_call.args)
        print(f"CORRECT CALL   {scenario.correct_call.endpoint} {json.dumps(scenario.correct_call.args)}")
        print(f"   replayed now: ERP answered RTN_CD {result.return_code} ({result.body.get('RTN_MSG')}); "
              f"diff matches the stored label: {diff == scenario.expected_state_diff}")
        print(_changed_rows(diff))
    if scenario.trap_call is not None:
        _fresh(sandbox, scenario)
        result, diff = sandbox.call_and_diff(scenario.trap_call.endpoint, scenario.trap_call.args)
        stopped = "the ERP does NOT stop it" if result.accepted else "the ERP refuses it"
        print(f"TRAP CALL      {scenario.trap_call.endpoint} {json.dumps(scenario.trap_call.args)}")
        print(f"   replayed now: ERP answered RTN_CD {result.return_code} ({result.body.get('RTN_MSG')}); {stopped}")
        if result.accepted:
            print(_changed_rows(diff))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and re-verify benchmark scenarios.")
    parser.add_argument("scenario_ids", nargs="*")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--subtype")
    parser.add_argument("--category")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=None, help="fix the random sample")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()

    scenarios = load_scenarios(options.scenarios)
    if options.list:
        for (category, subtype), count in sorted(Counter((s.category, s.subtype) for s in scenarios).items()):
            print(f"{category:<12} {subtype:<32} {count:>4}")
        return
    chosen = [s for s in scenarios
              if (not options.scenario_ids or s.scenario_id in options.scenario_ids)
              and (not options.subtype or s.subtype == options.subtype)
              and (not options.category or s.category == options.category)]
    if options.sample:
        chosen = random.Random(options.seed).sample(chosen, min(options.sample, len(chosen)))
    sandbox = ErpSandbox()
    for scenario in chosen:
        show(scenario, sandbox)
    sandbox.close()
    print(f"{len(chosen)} scenario(s) shown")


if __name__ == "__main__":
    main()
