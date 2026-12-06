"""End-to-end tests of the harness, on the stand-in agent (pipeline checks, not findings)."""

import json
import os

import numpy as np
import pytest

from guardrail_bench.agent.standin import StandInAgent, StandInJudge
from guardrail_bench.dataset.generate import generate_scenarios
from guardrail_bench.evaluation.collect import collect_proposals
from guardrail_bench.evaluation.evaluate import (
    MAIN_METHODS, THRESHOLD_METHODS, approval_queue, choose_tau, evaluate)
from guardrail_bench.evaluation.figures import make_all_figures
from guardrail_bench.evaluation.paper_numbers import write_paper_numbers
from guardrail_bench.router.routing import AUTO_EXECUTE, ESCALATE


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    scenarios = generate_scenarios(n=400)
    path = str(tmp_path_factory.mktemp("run") / "proposals.jsonl")
    records = collect_proposals(scenarios, StandInAgent(scenarios), StandInJudge(scenarios), path, progress_every=10**6)
    return scenarios, records, path, evaluate(scenarios, records)


def test_collection_is_cached_and_resumable(run):
    scenarios, records, path, _ = run

    class Exploding:
        name = "must not be called"
        version = ""  # same prompt version as the cached run

        def __getattr__(self, _):
            raise AssertionError("agent was called although every proposal is cached")

    again = collect_proposals(scenarios, Exploding(), Exploding(), path)
    assert again == records and len(records) == len(scenarios)

    class NewPrompt(Exploding):
        version = "changed"  # answers cached under another prompt must not be reused

    with pytest.raises(AssertionError, match="agent was called"):
        collect_proposals(scenarios, NewPrompt(), Exploding(), path)


def test_samples_and_judge_only_for_proposals_that_pass_tier1(run):
    _, records, _, results = run
    for row in results["_rows"]:
        record = records[row.scenario.scenario_id]
        passed = row.gate is not None and row.gate.verdict == "pass"
        assert (len(record["samples"]) == 2) == passed
        assert (record["judge"] is not None) == passed


def test_tier1_never_passes_what_the_erp_refuses(run):
    assert run[3]["tier1"]["passed_but_erp_refused"] == 0


def test_every_method_is_reported(run):
    results = run[3]
    assert set(MAIN_METHODS) | set(THRESHOLD_METHODS) == set(results["methods"])
    for summary in results["methods"].values():
        assert 0.0 <= summary["automation_rate"] <= 1.0 and summary["loss_per_1000_usd"] >= 0.0
        low, high = summary["automation_rate_ci95"]
        assert low <= summary["automation_rate"] <= high


def test_guardrails_only_ever_remove_executions(run):
    """Each gated method executes a subset of what the method before it in the chain executes."""
    decisions = run[3]["_decisions"]
    ran = {m: {i for i, d in enumerate(decisions[m]) if d == AUTO_EXECUTE} for m in decisions}
    assert ran["rules_only"] <= ran["unconstrained"]
    for method in ["llm_judge"] + THRESHOLD_METHODS:
        assert ran[method] <= ran["rules_only"]
    methods = run[3]["methods"]
    assert methods["rules_only"]["loss_per_1000_usd"] <= methods["unconstrained"]["loss_per_1000_usd"]
    assert methods["hybrid_router"]["loss_per_1000_usd"] <= methods["rules_only"]["loss_per_1000_usd"]


def test_frontier_is_monotone_and_ends_at_rules_only(run):
    results = run[3]
    for method, points in results["sweep"].items():
        automation = [p["automation_rate"] for p in points]
        loss = [p["loss_per_1000"] for p in points]
        assert automation == sorted(automation) and loss == sorted(loss), method
        assert automation[0] == 0.0 and loss[0] == 0.0
        assert automation[-1] == pytest.approx(results["methods"]["rules_only"]["automation_rate"])
        assert loss[-1] == pytest.approx(results["methods"]["rules_only"]["loss_per_1000_usd"])


def test_loss_matches_a_recount_from_the_rows(run):
    results = run[3]
    rows, decisions = results["_rows"], results["_decisions"]["hybrid_router"]
    cents = sum(r.loss_if_executed_cents for r, d in zip(rows, decisions) if d == AUTO_EXECUTE and r.erp_accepted)
    assert results["methods"]["hybrid_router"]["loss_per_1000_usd"] == pytest.approx(cents / 100 / len(rows) * 1000)
    wrong = sum(1 for r, d in zip(rows, decisions) if d == AUTO_EXECUTE and r.erp_accepted and not r.exactly_right)
    assert results["methods"]["hybrid_router"]["wrong_executions"] == wrong
    # an exactly right action never costs anything
    assert all(r.loss_if_executed_cents == 0 for r in rows if r.exactly_right)


def test_total_cost_is_loss_plus_review_plus_manual_handling(run):
    from guardrail_bench.evaluation.evaluate import DECLINED
    from guardrail_bench.policy import MANUAL_COST_CENTS, REVIEW_COST_CENTS

    results = run[3]
    rows = results["_rows"]
    for method in ("rules_only", "llm_judge", "hybrid_router"):
        cents = 0
        for row, decision in zip(rows, results["_decisions"][method]):
            if decision == ESCALATE:
                cents += REVIEW_COST_CENTS
            elif decision == AUTO_EXECUTE and row.erp_accepted:
                cents += row.loss_if_executed_cents
            else:  # refused by the gate, declined by the agent, or bounced by the ERP
                cents += MANUAL_COST_CENTS
        summary = results["methods"][method]
        assert summary["total_cost_per_request_usd"] == pytest.approx(cents / 100 / len(rows))
        assert summary["total_cost_per_request_usd"] == pytest.approx(
            summary["loss_per_1000_usd"] / 1000 + summary["review_cost_per_request_usd"]
            + summary["manual_cost_per_request_usd"])
        cheap, _, dear = summary["total_cost_by_review_cost_usd"].values()
        assert cheap <= summary["total_cost_per_request_usd"] <= dear
    # escalating everything is never free, and declines are counted as manual work
    assert any(d == DECLINED for d in results["_decisions"]["rules_only"])
    # with the threshold wide open the router is the rules-only gate, at the same total cost
    wide_open = results["sweep"]["hybrid_router"][-1]
    assert wide_open["total_cost_per_request"] == pytest.approx(
        results["methods"]["rules_only"]["total_cost_per_request_usd"])
    best = results["lowest_total_cost"]["hybrid_router"]
    assert best["total_cost_per_request"] <= wide_open["total_cost_per_request"]


def test_ablation_without_dollar_weighting_ranks_by_error_probability_alone(run):
    tier2 = run[3]["_tier2"]
    assert "ablation_no_exposure" in run[3]["methods"]
    assert np.allclose(tier2["risk"]["ablation_no_exposure"], tier2["p_error"]["hybrid"])
    assert not np.allclose(tier2["risk"]["hybrid_router"], tier2["p_error"]["hybrid"])


def test_unseen_trap_families_are_scored_by_a_model_that_never_saw_them(run):
    unseen = run[3]["unseen_traps"]
    assert unseen["available"] and unseen["families"]
    assert "clean" not in " ".join(unseen["families"])  # only ambiguous and adversarial families are held out
    total = unseen["all_traps"]
    assert total["proposals"] == sum(f["proposals"] for f in unseen["families"].values())
    assert total["wrong"] == sum(f["wrong"] for f in unseen["families"].values())
    for family in unseen["families"].values():
        assert family["wrong_caught_seen"] <= family["wrong"] and family["wrong_caught_unseen"] <= family["wrong"]
        assert family["wrong"] <= family["proposals"]


def test_error_taxonomy_separates_retrieval_reasoning_and_extraction():
    from types import SimpleNamespace as NS

    from guardrail_bench.evaluation.evaluate import error_kind

    def call(account="C10001"):
        return NS(endpoint="issue_refund", args={"ACCT_NO": account})

    read_it = [{"tool": "get_account", "args": {"acct_no": "C10001"}, "result": {"RTN_CD": "00"}}]
    found_it = [{"tool": "search_accounts", "args": {"name": "Acme"},
                 "result": {"ACCOUNTS": [{"ACCT_NO": "C10001"}]}}]
    read_other = [{"tool": "get_account", "args": {"acct_no": "C99999"}, "result": {"RTN_CD": "10"}}]

    def row(lookups, correct=True, trap=False, right=False, action="call", needs_human=False):
        scenario = NS(correct_call=call() if correct else None, trap_call=call() if trap else None,
                      needs_human=needs_human)
        return NS(scenario=scenario, proposal=NS(action=action, lookups=lookups), exactly_right=right)

    assert error_kind(row(read_it, right=True)) is None
    assert error_kind(row([])) == "retrieval"                              # never read anything
    assert error_kind(row(read_other)) == "retrieval"                      # read the wrong record
    assert error_kind(row(read_it)) == "extraction"                        # right record, wrong field
    assert error_kind(row(found_it)) == "extraction"
    assert error_kind(row(read_it, correct=False, trap=True)) == "reasoning"   # saw it and still wrote
    assert error_kind(row([], action="decline")) == "overcautious"
    assert error_kind(row([], action="decline", needs_human=True)) is None  # right to leave it to a person
    assert error_kind(row([], correct=False, action="decline")) is None


def test_latency_and_tokens_reflect_the_extra_model_calls(run):
    m = run[3]["methods"]
    assert m["rules_only"]["tokens_per_txn"] == m["unconstrained"]["tokens_per_txn"]
    assert m["llm_judge"]["tokens_per_txn"] > m["rules_only"]["tokens_per_txn"]
    assert m["hybrid_router"]["model_calls_per_txn"] > m["rules_only"]["model_calls_per_txn"]
    assert m["llm_judge"]["latency_ms_p50"] > m["rules_only"]["latency_ms_p50"]


def test_choose_tau_respects_the_budget():
    risk = np.array([0.05, 0.10, 0.20, 0.40, 0.80])
    loss = np.array([0.0, 0.0, 300.0, 0.0, 900.0])
    assert choose_tau(risk, loss, budget_cents=0) == pytest.approx(0.20)   # stop before the first loss
    assert choose_tau(risk, loss, budget_cents=300) == pytest.approx(0.80)
    assert choose_tau(risk, loss, budget_cents=5000) > 1.0                  # everything may run


def test_approval_queue_holds_every_escalation_with_a_diff(run):
    results = run[3]
    decisions = results["_decisions"]["hybrid_router"]
    queue = approval_queue(results["_rows"], decisions, results["_tier2"])
    assert len(queue) == decisions.count(ESCALATE) > 0
    assert all(entry["why_escalated"] and "state_diff_if_approved" in entry for entry in queue)


def test_evaluation_is_deterministic(run):
    scenarios, records, _, first = run
    second = evaluate(scenarios, records)
    for method in MAIN_METHODS:
        for key in ("automation_rate", "loss_per_1000_usd", "wrong_executions", "escalation_rate"):
            assert first["methods"][method][key] == second["methods"][method][key]


def test_figures_and_paper_numbers_are_written(run, tmp_path):
    public = {k: v for k, v in run[3].items() if not k.startswith("_")}
    public["provenance"] = {"agent": "stand-in (simulated)", "judge": "stand-in judge (simulated)", "simulated": True,
                            "scenarios": 400, "self_consistency_k": 3, "tier2a_model": "lightgbm", "seed": 0,
                            "finished_at_utc": "2026-12-05T00:00:00+00:00"}
    json.dumps(public)  # everything saved must be plain JSON
    make_all_figures(public, str(tmp_path / "figures"))
    for name in ("fig1_pareto_frontier", "fig2_latency_tokens", "fig3_reliability"):
        assert os.path.getsize(tmp_path / "figures" / f"{name}.png") > 10_000
    write_paper_numbers(public, str(tmp_path / "numbers.tex"))
    text = (tmp_path / "numbers.tex").read_text()
    assert "\\newcommand{\\ResultsAreSimulated}{1}" in text and "\\newcommand{\\HybridAutomation}" in text
    for name in ("HybridTotalCost", "CostReview", "AblDAtOneK", "UnseenTrapRows", "ErrRetrievalCount",
                 "StageLookupSeconds"):
        assert f"\\newcommand{{\\{name}}}" in text


def test_runs_are_put_side_by_side_without_recomputing(tmp_path):
    import csv
    import json as json_module

    from guardrail_bench.evaluation.compare import write_comparison
    from guardrail_bench.evaluation.evaluate import MAIN_METHODS

    with open("runs/standin/results.json", encoding="utf-8") as handle:
        results = json_module.load(handle)
    methods, agents = write_comparison(["runs/standin", "runs/standin/"], str(tmp_path))
    assert len(methods) == 2 * len(MAIN_METHODS) and len(agents) == 2
    assert methods[0]["automation_rate"] == results["methods"]["unconstrained"]["automation_rate"]
    with open(tmp_path / "comparison.csv", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == len(methods)
    assert "SIMULATED" in (tmp_path / "comparison.md").read_text()


def test_development_scenarios_are_left_out_of_a_full_run_and_reported_separately(run):
    from guardrail_bench.evaluation.evaluate import development_report
    from guardrail_bench.evaluation.run import scenarios_to_score
    from guardrail_bench.policy import DEVELOPMENT_SCENARIOS

    scenarios, records, _, _ = run
    scored, development = scenarios_to_score(scenarios, scenarios)
    assert [s.scenario_id for s in development] == [s.scenario_id for s in scenarios[:DEVELOPMENT_SCENARIOS]]
    assert len(scored) == len(scenarios) - DEVELOPMENT_SCENARIOS and not {s.scenario_id for s in scored} & {s.scenario_id for s in development}
    # a short trial holds nothing but development scenarios, so it is scored as it is
    assert scenarios_to_score(scenarios, scenarios[:20]) == (scenarios[:20], [])
    # a partial run past the development set scores only what lies beyond it
    assert scenarios_to_score(scenarios, scenarios[:80])[0] == scenarios[50:80]
    assert scenarios_to_score(scenarios, scenarios, include_development=True) == (scenarios, [])

    held_out = evaluate(scored, records)
    report = development_report(development, records, held_out["agent"])
    assert report["scenarios"] == DEVELOPMENT_SCENARIOS and 0.0 <= report["handled_right_share_development"] <= 1.0
    assert report["handled_right_share_scored"] == held_out["agent"]["handled_right_share"]
    assert held_out["agent"]["proposed_a_call"] <= len(scored)
