"""Phase 1 of a run: ask the agent (and the judge) about every scenario, once.

All five architectures are compared on the SAME agent proposals; they
differ only in what stands between the proposal and the ERP. So the model
work is done once here and cached to proposals.jsonl:

    proposal  the agent's first answer
    samples   k-1 extra rollouts of the final answer (for Tier 2b), made to differ by temperature
              or by rearranging the evidence, depending on the agent's rollout mode
    judge     the second model's verdict (for the judge baseline)

Samples and the judge are only requested for proposals that pass Tier 1,
because a proposal Tier 1 stops never reaches them. The file is appended
to as it goes, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from ..dataset.schema import Scenario
from ..erp.sandbox import ErpSandbox
from ..router.tier1 import deterministic_gate

SELF_CONSISTENCY_K = 3


def start_scenario(sandbox: ErpSandbox, scenario: Scenario) -> None:
    """Fresh seed plus the scenario's setup calls."""
    sandbox.reset()
    for call in scenario.setup_calls:
        if not sandbox.call(call.endpoint, call.args).accepted:
            raise RuntimeError(f"{scenario.scenario_id}: setup call was rejected")


def load_records(path: str) -> dict[str, dict[str, Any]]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return {record["scenario_id"]: record for record in map(json.loads, filter(str.strip, handle))}


def collect_proposals(scenarios: list[Scenario], agent, judge, out_path: str,
                      k: int = SELF_CONSISTENCY_K, progress_every: int = 25) -> dict[str, dict[str, Any]]:
    # A cached record is reused only if it was made for exactly this request text,
    # so regenerating the dataset can never silently mix old answers with new requests.
    # It is also tied to the agent's prompt version, so answers from an older prompt are redone.
    version = getattr(agent, "version", "")
    fingerprint = {s.scenario_id: hashlib.sha256((s.request_text + version).encode()).hexdigest()[:16]
                   for s in scenarios}
    records = {sid: r for sid, r in load_records(out_path).items()
               if fingerprint.get(sid) == r.get("request_fingerprint")}
    todo = [s for s in scenarios if s.scenario_id not in records]
    if not todo:
        return records
    sandbox, started = ErpSandbox(), time.time()
    with open(out_path, "a", encoding="utf-8") as handle:
        for done, scenario in enumerate(todo, start=1):
            start_scenario(sandbox, scenario)
            proposal = agent.propose(scenario.scenario_id, scenario.request_text, sandbox)
            samples, verdict = [], None
            if proposal.action == "call":
                conn = sandbox.connection()
                gate = deterministic_gate(proposal.endpoint, proposal.args, conn)
                conn.close()
                if gate.verdict == "pass":
                    samples = agent.resample(scenario.scenario_id, scenario.request_text, proposal, k - 1, sandbox)
                    verdict = judge.review(scenario.scenario_id, scenario.request_text, proposal)
            record = {
                "scenario_id": scenario.scenario_id,
                "request_fingerprint": fingerprint[scenario.scenario_id],
                "model": getattr(agent, "name", ""),  # so an uploaded file says which model made it
                "agent_version": version,
                "proposal": proposal.model_dump(),
                "samples": [s.model_dump() for s in samples],
                "judge": verdict.model_dump() if verdict else None,
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            records[scenario.scenario_id] = record
            if done % progress_every == 0 or done == len(todo):
                rate = (time.time() - started) / done
                print(f"  collected {done}/{len(todo)}  ({rate:.1f}s per scenario, "
                      f"about {rate * (len(todo) - done) / 60:.0f} min left)", flush=True)
    sandbox.close()
    return records
