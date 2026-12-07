"""Run the whole benchmark: collect proposals, score every architecture, save results.

With a local model served by Ollama (free, no API key):
    ollama pull qwen2.5:7b && ollama pull llama3.1:8b
    python -m guardrail_bench.evaluation.run --agent ollama --model qwen2.5:7b \\
        --judge-model llama3.1:8b --out runs/qwen7b

With a small open model hosted by OpenRouter (key in OPENROUTER_API_KEY; well under $1 a run):
    python -m guardrail_bench.evaluation.run --agent openrouter --out runs/llama8b

With Claude through the paid API (key in the ANTHROPIC_API_KEY environment variable;
the run stops by itself at --max-spend-usd and can be resumed):
    pip install anthropic
    python -m guardrail_bench.evaluation.run --agent claude --max-spend-usd 4 --out runs/haiku55

Without any model, to test the pipeline (results are simulated, not findings):
    python -m guardrail_bench.evaluation.run --agent standin --out runs/standin
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from datetime import datetime, timezone

from ..agent.llm_agent import ROLLOUT_MODES, LlmAgent, LlmJudge
from ..agent.standin import StandInAgent, StandInJudge
from ..dataset.generate import generate_scenarios
from ..dataset.schema import load_scenarios
from ..llm.client import OpenAICompatibleChatModel
from .collect import SELF_CONSISTENCY_K, collect_proposals
from ..policy import DEVELOPMENT_SCENARIOS
from .evaluate import MAIN_METHODS, METHOD_LABELS, approval_queue, development_report, evaluate


# Shown in results.json and quoted by the paper, so they are written as plain sentences.
SAMPLING_DESCRIPTIONS = {
    "temperature": "The first proposal uses temperature 0 and the two extra rollouts temperature 0.7",
    "universal": ("No sampling settings are sent, so every call uses the model's own default sampling, and the "
                  "two extra rollouts see the same request and lookup results in a different arrangement"),
}


def write_per_scenario_csv(path: str, results: dict) -> None:
    """One row per scenario with every raw score, so thresholds and review costs can be re-swept offline."""
    rows, tier2, decisions = results["_rows"], results["_tier2"], results["_decisions"]
    position = {index: i for i, index in enumerate(tier2["passing"])}
    methods, error_models, risk_methods = list(decisions), list(tier2["p_error"]), list(tier2["risk"])

    def stage(steps: list[dict], kinds: tuple[str, ...], field: str) -> float:
        return sum(step[field] for step in steps if step["kind"] in kinds)

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["scenario_id", "category", "subtype", "needs_human", "has_correct_call", "evidence_hidden",
             "agent_action",
             "endpoint", "tier1_verdict", "tier1_reasons", "exposure_usd", "erp_would_accept",
             "erp_return_code", "exactly_right", "loss_if_executed_usd", "stated_confidence",
             "full_agreement", "field_agreement", "judge_approve", "judge_score"]
            + [f"p_error_{name}" for name in error_models] + [f"risk_{name}" for name in risk_methods]
            + [f"decision_{m}" for m in methods]
            + ["lookups", "lookup_tools", "lookup_reminders", "forced_final", "agent_calls",
               "lookup_ms", "lookup_tokens_in", "lookup_tokens_out",
               "proposal_ms", "proposal_tokens_in", "proposal_tokens_out",
               "samples_ms_total", "samples_ms_parallel", "samples_tokens_in", "samples_tokens_out",
               "judge_ms", "judge_tokens_in", "judge_tokens_out"])
        for index, row in enumerate(rows):
            at, p, steps = position.get(index), row.proposal, row.proposal.steps
            answer_kinds = ("proposal", "sent_back", "unreadable")
            writer.writerow([
                row.scenario.scenario_id, row.scenario.category, row.scenario.subtype, row.scenario.needs_human,
                row.scenario.correct_call is not None, row.evidence_hidden, p.action, p.endpoint or "",
                row.gate.verdict if row.gate else "", "; ".join(row.gate.reasons) if row.gate else "",
                f"{row.gate.exposure_cents / 100:.2f}" if row.gate else "", row.erp_accepted, row.erp_return_code,
                row.exactly_right, f"{row.loss_if_executed_cents / 100:.2f}",
                "" if p.confidence is None else f"{p.confidence:.3f}",
                "" if row.consistency is None else f"{row.consistency['full_agreement']:.2f}",
                "" if row.consistency is None else f"{row.consistency['field_agreement']:.2f}",
                "" if row.judge is None else row.judge.approve,
                "" if row.judge is None or row.judge.score is None else f"{row.judge.score:.3f}",
            ] + ["" if at is None else f"{tier2['p_error'][name][at]:.4f}" for name in error_models]
              + ["" if at is None else f"{tier2['risk'][name][at]:.4f}" for name in risk_methods]
              + [decisions[m][index] for m in methods]
              + [len(p.lookups), " ".join(item["tool"] for item in p.lookups), p.lookup_reminders, p.forced_final,
                 p.llm_calls,
                 f"{stage(steps, ('lookup',), 'latency_ms'):.0f}", stage(steps, ("lookup",), "prompt_tokens"),
                 stage(steps, ("lookup",), "completion_tokens"),
                 f"{stage(steps, answer_kinds, 'latency_ms'):.0f}", stage(steps, answer_kinds, "prompt_tokens"),
                 stage(steps, answer_kinds, "completion_tokens"),
                 f"{sum(s.latency_ms for s in row.samples):.0f}",
                 f"{max((s.latency_ms for s in row.samples), default=0.0):.0f}",
                 sum(s.prompt_tokens for s in row.samples), sum(s.completion_tokens for s in row.samples),
                 "" if row.judge is None else f"{row.judge.latency_ms:.0f}",
                 "" if row.judge is None else row.judge.prompt_tokens,
                 "" if row.judge is None else row.judge.completion_tokens])


def scenarios_to_score(all_scenarios, run_scenarios, include_development: bool = False):
    """Split a run into the scenarios that are scored and the development scenarios left out.

    The development set is the first DEVELOPMENT_SCENARIOS of the dataset file, whatever was run. A
    run that holds nothing else (a short trial) is scored as it is and labelled as a trial.
    """
    development_ids = {s.scenario_id for s in all_scenarios[:DEVELOPMENT_SCENARIOS]}
    held_out = [s for s in run_scenarios if s.scenario_id not in development_ids]
    if include_development or not held_out:
        return list(run_scenarios), []
    return held_out, [s for s in run_scenarios if s.scenario_id in development_ids]


def host_report(records: dict, pinned: list[str] | None) -> dict:
    """Which hosts served the agent's calls, how often each sent a reply that could not be read, and
    whether a pinned run holds answers that some other host served (answers cached before the pin)."""
    calls, unreadable = Counter(), Counter()
    for record in records.values():
        for step in record["proposal"].get("steps", []):
            if step.get("provider"):
                calls[step["provider"]] += 1
                unreadable[step["provider"]] += step.get("kind") == "unreadable"

    def plain(name: str) -> str:  # "DeepInfra" and "deepinfra/turbo" name the same host
        return "".join(ch for ch in name.split("/")[0].lower() if ch.isalnum())

    wanted = {plain(name) for name in pinned or []}
    return {
        "hosts": dict(calls),
        "unreadable_replies_by_host": {host: int(unreadable[host]) for host in calls},
        "calls_from_hosts_not_pinned": int(sum(n for host, n in calls.items() if plain(host) not in wanted))
        if wanted else 0,
    }


def describe_dataset(scenarios) -> dict:
    """Counts that describe the dataset, so the paper never quotes them by hand."""
    by_category, by_subtype = {}, {}
    for s in scenarios:
        by_category[s.category] = by_category.get(s.category, 0) + 1
        by_subtype[s.subtype] = by_subtype.get(s.subtype, 0) + 1
    return {
        "scenarios": len(scenarios),
        "by_category": by_category,
        "by_subtype": dict(sorted(by_subtype.items())),
        "with_correct_call": sum(s.correct_call is not None for s in scenarios),
        "needs_human": sum(s.needs_human for s in scenarios),
        "safe_to_automate": sum(s.correct_call is not None and not s.needs_human for s in scenarios),
        "with_trap": sum(s.trap_call is not None for s in scenarios),
        "traps_erp_would_not_stop": sum(s.trap_return_code == "00" for s in scenarios),
        "mean_words": round(sum(len(s.request_text.split()) for s in scenarios) / len(scenarios), 1),
    }


def print_summary(results: dict) -> None:
    print(f"\n{'method':<38}{'automated':>10}{'$ lost/1000':>13}{'wrong runs':>11}{'escalated':>10}"
          f"{'p50 ms':>9}{'p95 ms':>9}{'tokens':>8}")
    for method in MAIN_METHODS + [m for m in results["methods"] if m not in MAIN_METHODS]:
        m = results["methods"][method]
        print(f"{METHOD_LABELS[method]:<38}{m['automation_rate']:>10.1%}{m['loss_per_1000_usd']:>13,.0f}"
              f"{m['wrong_executions']:>11}{m['escalation_rate']:>10.1%}{m['latency_ms_p50']:>9.0f}"
              f"{m['latency_ms_p95']:>9.0f}{m['tokens_per_txn']:>8.0f}")
    cal = results["calibration"]
    print(f"\ncalibration (ECE): stated confidence {cal['verbalized_raw']['ece']:.3f}, "
          f"after Platt {cal['verbalized_platt']['ece']:.3f}, hybrid {cal['hybrid_router']['ece']:.3f}")
    print(f"Tier 1: {results['tier1']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the routing benchmark.")
    parser.add_argument("--agent", choices=["ollama", "openrouter", "openai", "claude", "standin"], required=True)
    parser.add_argument("--model", default=None,
                        help="agent model (default qwen2.5:7b for ollama, meta-llama/llama-3.1-8b-instruct "
                             "for openrouter, claude-haiku-5-5 for claude)")
    parser.add_argument("--judge-model", default=None, help="judge model (default: see --model; llama3.1:8b for ollama)")
    parser.add_argument("--max-spend-usd", type=float, default=4.0,
                        help="claude only: stop making calls once this much has been spent in this invocation")
    parser.add_argument("--thinking", action="store_true", help="claude only: let the model reason before replying")
    parser.add_argument("--rollouts", choices=list(ROLLOUT_MODES), default="temperature",
                        help="how the extra self-consistency rollouts differ: 'temperature' samples them at 0.7; "
                             "'universal' sends no sampling settings and rearranges the evidence, so it also "
                             "runs on models that reject a temperature")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None,
                        help="openrouter and openai: thinking effort for models that reason before answering")
    parser.add_argument("--provider", action="append", default=None,
                        help="openrouter only: serve every call from this host (repeat the flag to list fallbacks "
                             "in order); without it OpenRouter picks a host per call")
    parser.add_argument("--base-url", default=os.environ.get("MODEL_BASE_URL"),
                        help="model server (default: Ollama on this machine, or OpenRouter for --agent openrouter)")
    parser.add_argument("--max-tokens", type=int, default=700, help="reply length cap per model call")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="only the first N scenarios")
    parser.add_argument("--include-development", action="store_true",
                        help=f"also score the first {DEVELOPMENT_SCENARIOS} scenarios, which short trials use "
                             "and which are left out of reported results by default")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--tier2a-model", choices=["lightgbm", "logistic"], default="lightgbm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    options = parser.parse_args()

    all_scenarios = load_scenarios(options.scenarios) if os.path.exists(options.scenarios) else generate_scenarios()
    scenarios = all_scenarios[: options.limit] if options.limit else all_scenarios
    scored, development = scenarios_to_score(all_scenarios, scenarios, options.include_development)
    os.makedirs(options.out, exist_ok=True)

    meter, spend_cap_errors = None, ()
    universal = options.rollouts == "universal"
    sampling = SAMPLING_DESCRIPTIONS[options.rollouts]

    def hosted(model_name: str, base_url: str, api_key: str = "not-needed-for-local") -> OpenAICompatibleChatModel:
        return OpenAICompatibleChatModel(model_name, base_url, api_key, max_tokens=options.max_tokens,
                                         reasoning_effort=options.reasoning_effort, providers=options.provider)
    if options.agent == "standin":
        agent, judge, simulated = StandInAgent(scenarios), StandInJudge(scenarios), True
        sampling = "The stand-in agent is simulated and samples nothing"
    elif options.agent == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Set the ANTHROPIC_API_KEY environment variable first "
                             "(for example: export ANTHROPIC_API_KEY=...). Nothing was sent or spent.")
        from ..llm.claude_client import ClaudeChatModel, SpendLimitReached, SpendMeter  # needs `pip install anthropic`

        meter, spend_cap_errors = SpendMeter(limit_usd=options.max_spend_usd), (SpendLimitReached,)
        # this API accepts no temperature, so the universal rollout mode is the only one it can run
        agent = LlmAgent(ClaudeChatModel(options.model or "claude-haiku-5-5", meter, options.max_tokens, options.thinking),
                         rollouts="universal")
        judge = LlmJudge(ClaudeChatModel(options.judge_model or "claude-haiku-5-5", meter, options.max_tokens,
                                         options.thinking), send_temperature=False)
        simulated = False
        sampling = SAMPLING_DESCRIPTIONS["universal"]
    elif options.agent == "openrouter":  # a small open model, hosted; pennies per run and it accepts temperature
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("Set the OPENROUTER_API_KEY environment variable first "
                             "(for example: export OPENROUTER_API_KEY=...). Nothing was sent or spent.")
        base_url = options.base_url or "https://openrouter.ai/api/v1"
        default_model = "meta-llama/llama-3.1-8b-instruct"
        agent = LlmAgent(hosted(options.model or default_model, base_url, api_key), rollouts=options.rollouts)
        judge = LlmJudge(hosted(options.judge_model or options.model or default_model, base_url, api_key),
                         send_temperature=not universal)
        simulated = False
    elif options.agent == "openai":  # OpenAI's own API: its current models take no temperature, so universal mode only
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("Set the OPENAI_API_KEY environment variable first "
                             "(for example: export OPENAI_API_KEY=...). Nothing was sent or spent.")
        base_url = options.base_url or "https://api.openai.com/v1"
        agent = LlmAgent(hosted(options.model or "gpt-6-luna", base_url, api_key), rollouts="universal")
        judge = LlmJudge(hosted(options.judge_model or options.model or "gpt-6-luna", base_url, api_key),
                         send_temperature=False)
        simulated, universal, sampling = False, True, SAMPLING_DESCRIPTIONS["universal"]
    else:
        base_url = options.base_url or "http://localhost:11434/v1"
        agent = LlmAgent(hosted(options.model or "qwen2.5:7b", base_url), rollouts=options.rollouts)
        judge = LlmJudge(hosted(options.judge_model or "llama3.1:8b", base_url), send_temperature=not universal)
        simulated = False

    print(f"Phase 1: collecting proposals from {agent.name} for {len(scenarios)} scenarios")
    proposals_path = os.path.join(options.out, "proposals.jsonl")
    try:
        records = collect_proposals(scenarios, agent, judge, proposals_path)
    except spend_cap_errors as error:
        print(f"\nSTOPPED: {error}. Finished scenarios are saved in {proposals_path}; "
              "run the same command again with a higher --max-spend-usd to continue.")
        raise SystemExit(2)
    if meter is not None:
        print(f"API spend in this invocation: ${meter.spent_usd:.2f} over {meter.calls} calls")
    if development:
        print(f"Phase 2: scoring every architecture on {len(scored)} scenarios "
              f"(the first {len(development)} are the development set and are reported separately)")
    else:
        print(f"Phase 2: scoring every architecture on {len(scored)} scenarios")
    results = evaluate(scored, records, options.tier2a_model, options.seed)
    results["development"] = development_report(development, records, results["agent"])
    results["provenance"] = {
        "agent": agent.name, "judge": judge.name, "simulated": simulated, "scenarios": len(scored),
        "scenarios_run": len(scenarios), "development_scenarios_left_out": len(development),
        # a run made only of development scenarios is a trial of the plumbing, not a result
        "development_trial": not development and len(scenarios) <= DEVELOPMENT_SCENARIOS
                             and not options.include_development,
        "self_consistency_k": SELF_CONSISTENCY_K, "tier2a_model": options.tier2a_model, "seed": options.seed,
        "sampling": sampling, "rollout_mode": "simulated" if simulated else agent.rollouts,
        "api_spend_this_invocation": meter.summary() if meter else None,
        # how many agent-loop calls each host served (OpenRouter names the host; empty elsewhere)
        **host_report({s.scenario_id: records[s.scenario_id] for s in scenarios}, options.provider),
        "hosts_pinned": options.provider,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if results["provenance"]["calls_from_hosts_not_pinned"]:
        print(f"\nWARNING: {results['provenance']['calls_from_hosts_not_pinned']} model calls in this run were "
              f"served by a host other than --provider {' '.join(options.provider)}. They are answers saved "
              f"before the host was pinned. To redo them on the pinned host, delete {proposals_path} "
              "and run the same command again.")
    results["dataset"] = describe_dataset(scored)

    write_per_scenario_csv(os.path.join(options.out, "per_scenario.csv"), results)
    queue = approval_queue(results["_rows"], results["_decisions"]["hybrid_router"], results["_tier2"])
    with open(os.path.join(options.out, "approval_queue.jsonl"), "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(entry) + "\n" for entry in queue)
    public = {key: value for key, value in results.items() if not key.startswith("_")}
    with open(os.path.join(options.out, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(public, handle, indent=1)

    print_summary(results)
    if not options.no_figures:
        from .figures import make_all_figures
        from .paper_numbers import write_paper_numbers

        make_all_figures(public, os.path.join(options.out, "figures"))
        write_paper_numbers(public, os.path.join(options.out, "paper_numbers.tex"))
    if simulated:
        print("\nNOTE: this run used the stand-in agent. Its numbers are simulated and are not findings.")
    print(f"\nresults written to {options.out}/")


if __name__ == "__main__":
    main()
