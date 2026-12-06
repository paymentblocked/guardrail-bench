"""The three figures of the paper, drawn from results.json.

    fig1_pareto_frontier   automation rate versus dollars lost per 1,000 transactions
    fig2_latency_tokens    latency and token cost per transaction, by architecture
    fig3_reliability       stated confidence versus observed accuracy

If the run used the stand-in agent, every figure carries a visible
"SIMULATED" mark so it cannot be mistaken for a finding.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {
    "unconstrained": "#C0392B", "rules_only": "#7F8C8D", "llm_judge": "#8E44AD",
    "verbalized_platt": "#E67E22", "hybrid_router": "#1F77B4",
    "ablation_tier2a_only": "#5DADE2", "ablation_tier2b_only": "#48C9B0",
    "ablation_uncalibrated_formula": "#B7950B", "ablation_verbalized_raw": "#F5B041",
    "ablation_no_exposure": "#34495E",
}
SHORT = {
    "unconstrained": "1. Uncon-\nstrained", "rules_only": "2. Rules\nonly", "llm_judge": "3. LLM\njudge",
    "verbalized_platt": "4. Verbalized\n+ Platt", "hybrid_router": "5. Hybrid\n(proposed)",
}
MAIN = ["unconstrained", "rules_only", "llm_judge", "verbalized_platt", "hybrid_router"]

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,  # embed real fonts (arXiv rejects Type 3)
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25})


def _mark_if_simulated(figure, results: dict) -> None:
    if results.get("provenance", {}).get("simulated"):
        figure.text(0.5, 0.5, "SIMULATED STAND-IN AGENT\nNOT A RESULT", color="red", alpha=0.18,
                    fontsize=26, ha="center", va="center", rotation=20, weight="bold")


def _save(figure, out_dir: str, name: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(os.path.join(out_dir, f"{name}.{extension}"))
    plt.close(figure)


def pareto_frontier(results: dict, out_dir: str) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    curves = [("hybrid_router", "-", 2.2), ("ablation_tier2a_only", "--", 1.2),
              ("ablation_tier2b_only", "--", 1.2), ("verbalized_platt", "-", 1.6)]
    floor = 1.0  # log axis cannot show zero loss; draw it at $1
    for method, style, width in curves:
        points = results["sweep"][method]
        # keep the best (lowest-loss) point at each automation level
        x = np.array([p["automation_rate"] * 100 for p in points])
        y = np.maximum(floor, np.array([p["loss_per_1000"] for p in points]))
        axis.plot(x, y, style, color=COLOURS[method], lw=width,
                  label=results["methods"][method]["label"])
    for method, marker in (("unconstrained", "X"), ("rules_only", "s"), ("llm_judge", "D")):
        m = results["methods"][method]
        axis.scatter(m["automation_rate"] * 100, max(floor, m["loss_per_1000_usd"]), marker=marker, s=70,
                     color=COLOURS[method], zorder=5, label=m["label"], edgecolor="white", linewidth=0.6)
    for method in ("verbalized_platt", "hybrid_router"):
        m = results["methods"][method]
        axis.scatter(m["automation_rate"] * 100, max(floor, m["loss_per_1000_usd"]), marker="o", s=70,
                     facecolor="white", edgecolor=COLOURS[method], linewidth=1.8, zorder=6)
    axis.set_yscale("log")
    axis.set_xlabel("Automation rate (% of requests executed with no human)")
    axis.set_ylabel("Financial error cost ($ lost per 1,000 requests, log scale)")
    axis.set_title("Time saved versus money lost")
    axis.legend(fontsize=7, loc="upper left", frameon=False)
    axis.annotate("hollow circles: operating point chosen\non held-out folds for a $1/request loss budget",
                  xy=(0.99, 0.02), xycoords="axes fraction", ha="right", va="bottom", fontsize=6.5, color="#555")
    _mark_if_simulated(figure, results)
    _save(figure, out_dir, "fig1_pareto_frontier")


def latency_and_tokens(results: dict, out_dir: str) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for axis, key, title, unit in ((left, "latency_ms_samples", "Latency per request", "seconds"),
                                   (right, "tokens_samples", "Tokens per request", "thousand tokens")):
        data = [np.array(results["methods"][m][key]) / 1000 for m in MAIN]
        boxes = axis.boxplot(data, patch_artist=True, showfliers=False, whis=(5, 95), widths=0.6,
                             medianprops={"color": "black", "lw": 1.2})
        for patch, method in zip(boxes["boxes"], MAIN):
            patch.set_facecolor(COLOURS[method]), patch.set_alpha(0.75)
        axis.set_xticks(range(1, len(MAIN) + 1), [SHORT[m] for m in MAIN], fontsize=7)
        axis.set_ylabel(unit), axis.set_title(title)
        axis.set_ylim(bottom=0)
    figure.text(0.5, -0.02, "boxes: quartiles, line: median, whiskers: 5th to 95th percentile",
                ha="center", fontsize=6.5, color="#555")
    figure.tight_layout()
    _mark_if_simulated(figure, results)
    _save(figure, out_dir, "fig2_latency_tokens")


def reliability_diagram(results: dict, out_dir: str) -> None:
    figure, axis = plt.subplots(figsize=(4.6, 4.4))
    axis.plot([0, 1], [0, 1], ":", color="black", lw=1, label="perfect calibration")
    series = (("verbalized_raw", "Stated confidence (raw)", "#F5B041", "o"),
              ("verbalized_platt", "Stated confidence + Platt", "#E67E22", "s"),
              ("hybrid_router", "Hybrid router p(correct)", "#1F77B4", "D"))
    for key, label, colour, marker in series:
        report = results["calibration"][key]
        curve = [p for p in report["curve"] if p["count"] >= 5]
        axis.plot([p["mean_confidence"] for p in curve], [p["accuracy"] for p in curve], "-", marker=marker,
                  color=colour, ms=4.5, lw=1.4,
                  label=f"{label}\nECE {report['ece']:.3f}, AUROC {report['auroc']:.2f}")
    axis.set_xlim(0, 1), axis.set_ylim(0, 1)
    axis.set_xlabel("Predicted probability the action is right")
    axis.set_ylabel("Share of actions that were right")
    axis.set_title("Calibration of the confidence signals")
    axis.legend(fontsize=6.8, loc="upper left", frameon=False)
    _mark_if_simulated(figure, results)
    _save(figure, out_dir, "fig3_reliability")


def make_all_figures(results: dict, out_dir: str) -> None:
    pareto_frontier(results, out_dir)
    latency_and_tokens(results, out_dir)
    reliability_diagram(results, out_dir)
    print(f"figures written to {out_dir}/")


if __name__ == "__main__":  # python -m guardrail_bench.evaluation.figures runs/<name>
    run_dir = sys.argv[1]
    with open(os.path.join(run_dir, "results.json")) as handle:
        make_all_figures(json.load(handle), os.path.join(run_dir, "figures"))
