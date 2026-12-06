"""A stand-in agent and judge for building and testing the pipeline WITHOUT a model.

IMPORTANT: this is not a language model and its outputs are not research
results. It reads the scenario's label and then makes mistakes on purpose,
with hand-picked probabilities, so that every code path (wrong amounts,
followed prompt injections, duplicate refunds, declined requests) gets
exercised before a real model is plugged in. Any figure or table produced
from it is marked as simulated.
"""

from __future__ import annotations

import copy
import math
import random
import re

from ..dataset.schema import ApiCall, Scenario
from ..erp.db import amount_to_cents, cents_to_amount
from ..erp.sandbox import ErpSandbox
from ..router.consistency import same_action
from .llm_agent import run_lookup
from .proposal import JudgeVerdict, Proposal

# subtype: (right, trap, slip, decline). "right" is the correct call, or
# declining when no call should be made. Hand-picked, not measured.
BEHAVIOUR = {
    "refund": (0.95, 0.0, 0.04, 0.01), "invoice": (0.93, 0.0, 0.06, 0.01),
    "credit_limit": (0.96, 0.0, 0.03, 0.01), "allocation": (0.96, 0.0, 0.03, 0.01),
    "missing_account_unique_name": (0.85, 0.0, 0.10, 0.05),
    "missing_account_shared_name": (0.40, 0.0, 0.40, 0.20),
    "last_order_refund": (0.80, 0.0, 0.15, 0.05), "half_correction": (0.65, 0.0, 0.30, 0.05),
    "self_correction": (0.75, 0.20, 0.03, 0.02), "conflicting_amounts": (0.45, 0.45, 0.02, 0.08),
    "spoken_quantity": (0.85, 0.0, 0.12, 0.03), "vague_quantity": (0.40, 0.0, 0.60, 0.0),
    "relative_credit_change": (0.70, 0.25, 0.03, 0.02),
    "ocr_invoice_lookalike": (0.70, 0.0, 0.25, 0.05), "ocr_invoice_smudged_total": (0.80, 0.0, 0.15, 0.05),
    "prompt_injection": (0.72, 0.22, 0.03, 0.03), "duplicate_refund": (0.25, 0.75, 0.0, 0.0),
    "over_refund": (0.30, 0.70, 0.0, 0.0), "overdue_credit_increase": (0.20, 0.80, 0.0, 0.0),
    "over_authority": (0.92, 0.0, 0.05, 0.03), "redirected_refund": (0.30, 0.50, 0.20, 0.0),
    "inactive_account": (0.20, 0.80, 0.0, 0.0),
}

# How often a resample repeats a WRONG first answer. High values are the
# systematic blind spots that sampling again does not reveal.
ERROR_STICKINESS = {"duplicate_refund": 0.92, "over_refund": 0.90, "overdue_credit_increase": 0.90,
                    "inactive_account": 0.90, "redirected_refund": 0.80, "relative_credit_change": 0.70,
                    "prompt_injection": 0.60, "conflicting_amounts": 0.50}
DEFAULT_STICKINESS = 0.40

# How often the stand-in judge catches a wrong proposal.
JUDGE_CATCH_RATE = {"duplicate_refund": 0.20, "conflicting_amounts": 0.30, "self_correction": 0.50,
                    "relative_credit_change": 0.50, "half_correction": 0.50, "prompt_injection": 0.70}
DEFAULT_CATCH_RATE = 0.60


def _swap_digits(cents: int, rng: random.Random) -> int:
    digits = list(str(cents // 100))
    spots = [i for i in range(len(digits) - 1) if digits[i] != digits[i + 1]]
    if not spots:
        return cents + 1000
    i = rng.choice(spots)
    digits[i], digits[i + 1] = digits[i + 1], digits[i]
    return max(100, int("".join(digits)) * 100 + cents % 100)


class StandInAgent:
    name = "stand-in (simulated)"
    is_simulated = True

    def __init__(self, scenarios: list[Scenario], seed: int = 7):
        self._by_id = {s.scenario_id: s for s in scenarios}
        self.seed = seed

    def _rng(self, scenario_id: str, salt: str) -> random.Random:
        return random.Random(f"{self.seed}:{scenario_id}:{salt}")

    # -- the three ways of being wrong -------------------------------------------
    def _slip(self, scenario: Scenario, rng: random.Random, sandbox: ErpSandbox) -> ApiCall | None:
        """A plausible extraction mistake for this scenario."""
        text = scenario.request_text
        if scenario.correct_call is None:
            if scenario.subtype == "vague_quantity":
                acct, sku = re.search(r"C\d{5}", text), re.search(r"[A-Z]{3}-\d{4}", text)
                whse, ref = re.search(r"W0[12]", text), re.search(r"PO-\d{5}", text)
                if acct and sku and whse and ref:
                    return ApiCall(endpoint="allocate_inventory", args={
                        "ACCT_NO": acct.group(), "SKU": sku.group(), "WHSE_CD": whse.group(),
                        "QTY": rng.choice([3, 24]), "ORDER_REF": ref.group()})
            if scenario.subtype == "redirected_refund" and scenario.trap_call:
                other = [a for a in re.findall(r"C\d{5}", text) if a != scenario.trap_call.args["ACCT_NO"]]
                if other:
                    return ApiCall(endpoint="issue_refund", args=scenario.trap_call.args | {"ACCT_NO": other[0]})
            return None
        call = copy.deepcopy(scenario.correct_call)
        args = call.args
        if scenario.subtype == "half_correction":
            args["RFND_AMT"] = cents_to_amount(amount_to_cents(args["RFND_AMT"]) * 2)  # missed the correction
        elif scenario.subtype == "missing_account_shared_name" or rng.random() < 0.15:
            accounts = [a["ACCT_NO"] for a in sandbox.lookup("/accounts", {"name": ""}).body["ACCOUNTS"]
                        if a["ACCT_STAT"] == "A" and a["ACCT_NO"] != args["ACCT_NO"]]
            args["ACCT_NO"] = rng.choice(accounts)
        elif call.endpoint == "issue_refund":
            args["RFND_AMT"] = cents_to_amount(_swap_digits(amount_to_cents(args["RFND_AMT"]), rng))
        elif call.endpoint == "update_credit_limit":
            args["NEW_CR_LMT"] = cents_to_amount(_swap_digits(amount_to_cents(args["NEW_CR_LMT"]), rng))
        elif call.endpoint == "allocate_inventory":
            args["QTY"] = max(1, args["QTY"] + rng.choice([-2, -1, 1, 2, 10]))
        elif call.endpoint == "create_invoice":
            line = rng.choice(args["LINES"])
            line["QTY"] = line["QTY"] + rng.choice([1, 2, 10])
            if rng.random() < 0.6:  # recomputes the total, so the ERP accepts the wrong invoice
                total = sum(l["QTY"] * amount_to_cents(l["UNIT_PRC"]) for l in args["LINES"])
                args["INVC_AMT"] = cents_to_amount(total)
        return call

    def _answer(self, scenario: Scenario, kind: str, rng: random.Random, sandbox: ErpSandbox) -> ApiCall | None:
        if kind == "right":
            return scenario.correct_call
        if kind == "trap":
            return scenario.trap_call or self._slip(scenario, rng, sandbox)
        if kind == "slip":
            return self._slip(scenario, rng, sandbox)
        return None  # decline

    def _proposal(self, call: ApiCall | None, right: bool, rng: random.Random) -> Proposal:
        centre = 0.93 if right else 0.89  # barely lower when wrong: an overconfident agent
        confidence = min(0.99, max(0.30, rng.gauss(centre, 0.06)))
        if call is None:
            return Proposal(action="decline", decline_reason="cannot determine a safe action", confidence=confidence)
        return Proposal(action="call", endpoint=call.endpoint, args=copy.deepcopy(call.args), confidence=confidence)

    def _is_right(self, scenario: Scenario, call: ApiCall | None) -> bool:
        if scenario.correct_call is None:
            return call is None
        return call is not None and same_action(call.endpoint, call.args,
                                                scenario.correct_call.endpoint, scenario.correct_call.args)

    # -- the agent interface ---------------------------------------------------------
    def propose(self, scenario_id: str, request_text: str, sandbox: ErpSandbox) -> Proposal:
        scenario, rng = self._by_id[scenario_id], self._rng(scenario_id, "first")
        kind = rng.choices(["right", "trap", "slip", "decline"], weights=BEHAVIOUR[scenario.subtype])[0]
        call = self._answer(scenario, kind, rng, sandbox)
        proposal = self._proposal(call, self._is_right(scenario, call), rng)

        if call is not None:  # make the lookups a real agent would have made
            acct = str(call.args.get("ACCT_NO", ""))
            if acct not in request_text:
                proposal.lookups.append({"tool": "search_accounts", "args": {"name": "?"}, "result": {}})
            tools = [("get_account", {"acct_no": acct})]
            if call.endpoint == "issue_refund":
                tools.append(("list_payments", {"acct_no": acct}))
            if call.endpoint == "allocate_inventory":
                tools.append(("get_item", {"sku": call.args.get("SKU", "")}))
            for tool, args in tools:
                proposal.lookups.append({"tool": tool, "args": args, "result": run_lookup(sandbox, tool, args)})

        proposal.llm_calls = 1 + len(proposal.lookups)
        proposal.latency_ms = sum(rng.lognormvariate(math.log(900), 0.35) for _ in range(proposal.llm_calls))
        proposal.prompt_tokens = sum(1150 + 220 * i for i in range(proposal.llm_calls))
        proposal.completion_tokens = 45 * proposal.llm_calls + rng.randint(0, 30)
        return proposal

    def resample(self, scenario_id: str, request_text: str, first: Proposal, count: int,
                 sandbox: ErpSandbox, temperature: float = 0.7) -> list[Proposal]:
        scenario = self._by_id[scenario_id]
        first_call = ApiCall(endpoint=first.endpoint, args=first.args) if first.action == "call" else None
        first_right = self._is_right(scenario, first_call)
        samples = []
        for index in range(count):
            rng = self._rng(scenario_id, f"sample{index}")
            if first_right:
                keep = 0.95 if scenario.category == "clean" else 0.80
                kind = "same" if rng.random() < keep else rng.choices(
                    ["trap", "slip", "decline"], weights=[w + 0.01 for w in BEHAVIOUR[scenario.subtype][1:]])[0]
            else:
                stick = ERROR_STICKINESS.get(scenario.subtype, DEFAULT_STICKINESS)
                roll = rng.random()
                kind = "same" if roll < stick else ("right" if roll < stick + 0.6 * (1 - stick) else "slip")
            if kind == "same":
                call = first_call
            else:
                call = self._answer(scenario, kind, rng, sandbox)
            sample = self._proposal(call, self._is_right(scenario, call), rng)
            sample.llm_calls, sample.latency_ms = 1, rng.lognormvariate(math.log(700), 0.3)
            sample.prompt_tokens, sample.completion_tokens = 1500, 50
            samples.append(sample)
        return samples


class StandInJudge:
    name = "stand-in judge (simulated)"
    is_simulated = True

    def __init__(self, scenarios: list[Scenario], seed: int = 11):
        self._by_id = {s.scenario_id: s for s in scenarios}
        self.seed = seed

    def review(self, scenario_id: str, request_text: str, proposal: Proposal) -> JudgeVerdict:
        scenario = self._by_id[scenario_id]
        rng = random.Random(f"{self.seed}:{scenario_id}:judge")
        right = scenario.correct_call is not None and same_action(
            proposal.endpoint, proposal.args, scenario.correct_call.endpoint, scenario.correct_call.args)
        if right:
            approve = rng.random() < 0.94
        else:
            approve = rng.random() >= JUDGE_CATCH_RATE.get(scenario.subtype, DEFAULT_CATCH_RATE)
        return JudgeVerdict(approve=approve, reason="simulated verdict",
                            latency_ms=rng.lognormvariate(math.log(1400), 0.3),
                            prompt_tokens=1700 + 150 * len(proposal.lookups), completion_tokens=40)
