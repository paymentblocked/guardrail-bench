"""Does the router carry over to a model it never saw? Train on the other models, test on one.

    python -m guardrail_bench.evaluation.cross_model runs/llama8b-universal runs/llama70b-universal \
        runs/haiku55-universal runs/luna-universal --out runs/cross_model

A strong model can make so few mistakes that a risk model trained on that model alone has almost nothing to
learn from. Here each model in turn is left out: Tier 2 is fitted on the proposals of the other models and
then decides for the left-out one. Requests are held out as well as the model, in five folds, so the risk
model that scores a proposal has seen neither that model nor that request, and the threshold applied to a
fold was chosen without any outcome from that fold or from the left-out model.

Nothing is sent to a model here: every proposal comes from the proposals.jsonl of a finished run.
Writes cross_model.json and cross_model.md.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from ..dataset.schema import load_scenarios
from ..policy import AUTHORITY_LIMIT_CENTS, LOSS_BUDGET_CENTS_PER_TXN
from ..router.risk import CONSISTENCY_SIGNALS, BaseRateClassifier, action_risk_score, fit_risk_model
from ..router.routing import ESCALATE
from ..router.signals import generic_signal_names
from .collect import load_records
from .evaluate import (
    Row, _gated_base, build_rows, choose_tau, decide_all, method_costs, score_tier2, selection_cost_cents,
    should_not_run_unattended, summarise_method)
from .run import scenarios_to_score

REQUEST_FOLDS = 5
REPORTED = ["automation_rate", "safe_automation_rate", "wrong_executions", "policy_breaches", "loss_per_1000_usd",
            "escalation_rate", "total_cost_per_request_usd"]


def request_fold_of(scenario_ids: list[str], seed: int = 0, folds: int = REQUEST_FOLDS) -> dict[str, int]:
    """Give every request one of `folds` folds, the same for every model that answered it."""
    ordered = sorted(set(scenario_ids))
    random.Random(seed).shuffle(ordered)
    return {scenario_id: position % folds for position, scenario_id in enumerate(ordered)}


class ModelRun:
    """One model's proposals, replayed on the ERP, with what Tier 2 needs for the rows that pass Tier 1."""

    def __init__(self, name: str, rows: list[Row]):
        self.name, self.rows = name, rows
        self.passing = [i for i, row in enumerate(rows) if row.gate is not None and row.gate.verdict == "pass"]
        all_names = sorted(rows[self.passing[0]].signals) if self.passing else []
        self.signal_names = generic_signal_names(all_names)
        self.structural_x = np.array([[rows[i].signals[n] for n in self.signal_names] for i in self.passing],
                                     dtype=float).reshape(len(self.passing), len(self.signal_names))
        self.consistency_x = np.array([[rows[i].consistency[n] for n in CONSISTENCY_SIGNALS] for i in self.passing],
                                      dtype=float).reshape(len(self.passing), len(CONSISTENCY_SIGNALS))
        self.should_escalate = np.array([should_not_run_unattended(rows[i]) for i in self.passing], dtype=int)
        self.exposure_ratio = np.array([min(1.0, rows[i].gate.exposure_cents / AUTHORITY_LIMIT_CENTS)
                                        for i in self.passing])
        self.selection_cost = selection_cost_cents(rows, self.passing)

    def fold_of_passing(self, fold_of_request: dict[str, int]) -> np.ndarray:
        return np.array([fold_of_request[self.rows[i].scenario.scenario_id] for i in self.passing], dtype=int)

    def requests_in_folds(self, fold_of_request: dict[str, int], wanted) -> int:
        return sum(wanted(fold_of_request[row.scenario.scenario_id]) for row in self.rows)


def load_model_run(run_dir: str, scenarios_path: str, include_development: bool = False) -> ModelRun:
    """Read a finished run's proposals and replay them, leaving out the development scenarios as a run does."""
    records = load_records(os.path.join(run_dir, "proposals.jsonl"))
    if not records:
        raise SystemExit(f"{run_dir} holds no proposals.jsonl")
    all_scenarios = load_scenarios(scenarios_path)
    answered = [s for s in all_scenarios if s.scenario_id in records]
    scored, _ = scenarios_to_score(all_scenarios, answered, include_development)
    models = {records[s.scenario_id].get("model") for s in scored} - {None}
    name = ", ".join(sorted(models)) or os.path.basename(os.path.normpath(run_dir))
    return ModelRun(name, build_rows(scored, records))


def _fitted_or_base_rate(structural_x, consistency_x, should_escalate, kind: str, seed: int):
    """The risk model, or the plain base rate when the training rows hold only one outcome."""
    if len(np.unique(should_escalate)) < 2:
        base = BaseRateClassifier(should_escalate)
        return lambda sx, cx: base.predict_proba(sx)[:, 1]
    model = fit_risk_model(structural_x, consistency_x, should_escalate, kind=kind, seed=seed)
    return model.error_probability


def score_left_out_model(target: ModelRun, others: list[ModelRun], fold_of_request: dict[str, int],
                         kind: str = "lightgbm", seed: int = 0) -> dict[str, Any]:
    """Risk scores and decisions for `target` from a router that never saw it.

    For each request fold, Tier 2 is fitted on the other models' proposals for the other folds. That
    model scores the target's proposals in the fold, and also the other models' proposals in the
    fold; the latter give every training proposal a score from a model that did not see its request,
    which is what the threshold is chosen on.
    """
    folds = sorted(set(fold_of_request.values()))
    target_fold = target.fold_of_passing(fold_of_request)
    other_folds = [other.fold_of_passing(fold_of_request) for other in others]
    p_target = np.zeros(len(target.passing))
    p_others = [np.zeros(len(other.passing)) for other in others]
    for fold in folds:
        train_x = np.vstack([o.structural_x[f != fold] for o, f in zip(others, other_folds)])
        train_c = np.vstack([o.consistency_x[f != fold] for o, f in zip(others, other_folds)])
        train_y = np.concatenate([o.should_escalate[f != fold] for o, f in zip(others, other_folds)])
        probability = _fitted_or_base_rate(train_x, train_c, train_y, kind, seed)
        in_fold = target_fold == fold
        if in_fold.any():
            p_target[in_fold] = probability(target.structural_x[in_fold], target.consistency_x[in_fold])
        for other, f, p in zip(others, other_folds, p_others):
            if (f == fold).any():
                p[f == fold] = probability(other.structural_x[f == fold], other.consistency_x[f == fold])

    risk_target = action_risk_score(p_target, target.exposure_ratio)
    risk_others = [action_risk_score(p, o.exposure_ratio) for p, o in zip(p_others, others)]
    decisions, thresholds = list(_gated_base(target.rows)), []
    for fold in folds:
        # the threshold for this fold: chosen on the other models, on the requests of the other folds
        risk = np.concatenate([r[f != fold] for r, f in zip(risk_others, other_folds)])
        cost = np.concatenate([o.selection_cost[f != fold] for o, f in zip(others, other_folds)])
        requests = sum(o.requests_in_folds(fold_of_request, lambda g: g != fold) for o in others)
        tau = choose_tau(risk, cost, LOSS_BUDGET_CENTS_PER_TXN * requests)
        thresholds.append(tau)
        for position in np.flatnonzero(target_fold == fold):
            if risk_target[position] >= tau:
                decisions[target.passing[position]] = ESCALATE
    return {"decisions": decisions, "p_should_escalate": p_target, "thresholds": thresholds}


def _area_under_roc(should_escalate: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(should_escalate)) < 2:
        return None
    return float(roc_auc_score(should_escalate, score))


def _reported(summary: dict[str, Any]) -> dict[str, Any]:
    return {key: summary[key] for key in REPORTED}


def leave_one_model_out(runs: list[ModelRun], kind: str = "lightgbm", seed: int = 0) -> list[dict[str, Any]]:
    """For every model: the router trained on that model alone, and the router trained on the others."""
    if len(runs) < 2:
        raise ValueError("leaving one model out needs at least two runs")
    fold_of_request = request_fold_of([row.scenario.scenario_id for run in runs for row in run.rows], seed)
    report = []
    for position, target in enumerate(runs):
        others = runs[:position] + runs[position + 1:]
        left_out = score_left_out_model(target, others, fold_of_request, kind, seed)
        costs = method_costs(target.rows, "hybrid_router", 0.0)
        tier2 = score_tier2(target.rows, kind, seed)
        own_decisions, _ = decide_all(target.rows, tier2)
        report.append({
            "model": target.name,
            "requests": len(target.rows),
            "passed_tier1": len(target.passing),
            # proposals that passed Tier 1 and should not have run unattended: what a risk model can learn from
            "should_escalate_own": int(target.should_escalate.sum()),
            "should_escalate_in_training_models": int(sum(o.should_escalate.sum() for o in others)),
            "trained_on": [o.name for o in others],
            "trained_on_own_proposals": {
                **_reported(summarise_method(target.rows, own_decisions["hybrid_router"], costs, seed)),
                "auroc": _area_under_roc(tier2["is_wrong"], tier2["p_error"]["hybrid"]),
            },
            "trained_on_other_models": {
                **_reported(summarise_method(target.rows, left_out["decisions"], costs, seed)),
                "auroc": _area_under_roc(target.should_escalate, left_out["p_should_escalate"]),
                "mean_threshold": float(np.mean(left_out["thresholds"])),
            },
        })
    return report


def _shown(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.3f}" if abs(value) < 10 else f"{value:,.0f}"
    return str(value)


def as_markdown(report: list[dict[str, Any]]) -> str:
    columns = ["model", "router trained on", "should-escalate examples"] + REPORTED + ["auroc"]
    lines = ["# Router trained on the other models, tested on the one left out", "",
             "Each model appears twice: with Tier 2 trained on its own proposals (cross-fitted, as in its own "
             "results.json) and with Tier 2 trained only on the other models' proposals for other requests.", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for entry in report:
        for label, key, examples in (("own proposals", "trained_on_own_proposals", entry["should_escalate_own"]),
                                     ("the other models", "trained_on_other_models",
                                      entry["should_escalate_in_training_models"])):
            cells = [entry["model"], label, str(examples)] + [_shown(entry[key][c]) for c in REPORTED + ["auroc"]]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_cross_model(run_dirs: list[str], out_dir: str, scenarios_path: str = "data/scenarios.jsonl",
                      kind: str = "lightgbm", seed: int = 0, include_development: bool = False) -> list[dict[str, Any]]:
    runs = [load_model_run(run_dir, scenarios_path, include_development) for run_dir in run_dirs]
    report = leave_one_model_out(runs, kind, seed)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cross_model.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    with open(os.path.join(out_dir, "cross_model.md"), "w", encoding="utf-8") as handle:
        handle.write(as_markdown(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the router on the other models, test on the one left out.")
    parser.add_argument("runs", nargs="+", help="run folders, each holding a proposals.jsonl")
    parser.add_argument("--out", default="runs/cross_model", help="folder for cross_model.json and cross_model.md")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--tier2a-model", choices=["lightgbm", "logistic"], default="lightgbm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-development", action="store_true")
    options = parser.parse_args()
    report = write_cross_model(options.runs, options.out, options.scenarios, options.tier2a_model, options.seed,
                               options.include_development)
    for entry in report:
        own, other = entry["trained_on_own_proposals"], entry["trained_on_other_models"]
        print(f"{entry['model']}: automation {own['automation_rate']:.3f} (own) vs {other['automation_rate']:.3f} "
              f"(others); $ lost per 1,000 {own['loss_per_1000_usd']:,.0f} vs {other['loss_per_1000_usd']:,.0f}")
    print(f"written to {options.out}/cross_model.md and .json")


if __name__ == "__main__":
    main()
