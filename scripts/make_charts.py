"""The figures, straight from reports/*.json.

    reports/fig_transfer.png     rendered-only against real-trained, and the gap
    reports/fig_real_budget.png  how many real photographs the renderer is worth
    reports/fig_ablation.png     what each randomisation axis is paying for
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
import numpy as np                     # noqa: E402

REPORTS = ROOT / "reports"
CHANCE = 1.0 / 3.0
BLUE, RED, GREY, GREEN = "#1f77b4", "#d1495b", "#6b6b6b", "#2a9d8f"


def _load(name: str) -> dict | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def transfer_figure(transfer, upper, baselines) -> Path:
    """The headline, with everything it has to be read against on the same axis."""
    bars = [("chance", CHANCE, 0.0, GREY),
            ("commonest grade", baselines["the commonest rendered grade"]
             ["balanced_accuracy"], 0.0, GREY),
            ("hand-built features", baselines["hand-built features"]
             ["balanced_accuracy"], 0.0, GREY),
            ("rendered only", transfer["mean"]["balanced_accuracy"],
             transfer["mean"]["spread"]["balanced_accuracy"], RED)]
    if upper:
        bars.append(("real images", upper["mean"]["balanced_accuracy"],
                     upper["mean"]["spread"]["balanced_accuracy"], BLUE))

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    for i, (label, value, spread, colour) in enumerate(bars):
        ax.bar([i], [value], yerr=[spread] if spread else None, capsize=4,
               color=colour, width=0.62)
        ax.text(i, value + 0.012, f"{value * 100:.1f}%", ha="center", fontsize=9)
    ax.axhline(CHANCE, color="#333333", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0, max(b[1] for b in bars) * 1.25)
    _style(ax, "", "balanced accuracy on real photographs",
           "Balanced accuracy, because the grades are not evenly sized")
    fig.tight_layout()
    out = REPORTS / "fig_transfer.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def budget_figure(budget, fine_tuned, transfer, upper) -> Path:
    """Where real photographs overtake the renderer, and where they stop mattering."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=160)
    for rows, label, colour in ((budget["rows"], "real photographs only", BLUE),
                                ((fine_tuned or {}).get("rows"),
                                 "rendered first, then real", GREEN)):
        if not rows:
            continue
        xs = [r["real_images"] for r in rows]
        ys = [r["balanced_accuracy"] for r in rows]
        errs = [r["spread"]["balanced_accuracy"] for r in rows]
        ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, linewidth=1.7,
                    color=colour, label=label)

    rendered = transfer["mean"]["balanced_accuracy"]
    ax.axhline(rendered, color=RED, linewidth=1.6,
               label=f"rendered only, no real images ({rendered * 100:.1f}%)")
    if upper:
        ax.axhline(upper["mean"]["balanced_accuracy"], color=BLUE,
                   linestyle=":", linewidth=1.4,
                   label="all available real images")
    ax.axhline(CHANCE, color="#333333", linestyle="--", linewidth=1, label="chance")
    ax.set_xscale("log")
    ax.set_xticks([r["real_images"] for r in budget["rows"]])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    _style(ax, "real photographs used for training (log scale)",
           "balanced accuracy on real photographs",
           "What the renderer is worth, in photographs somebody would have to label")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    out = REPORTS / "fig_real_budget.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def ablation_figure(ablation) -> Path:
    """Each axis switched off in turn: a short bar is an axis nobody need model."""
    axes_data = sorted(ablation["axes"].items(),
                       key=lambda kv: kv[1]["cost_of_removing"])
    labels = [k.replace("_", " ") for k, _ in axes_data]
    costs = [v["cost_of_removing"] * 100 for _, v in axes_data]

    fig, ax = plt.subplots(figsize=(7.2, 0.46 * len(labels) + 2.2), dpi=160)
    ax.barh(range(len(labels)), costs,
            color=[RED if c > 0 else GREY for c in costs], height=0.62)
    for i, c in enumerate(costs):
        ax.text(c + (0.3 if c >= 0 else -0.3), i, f"{c:+.1f}",
                va="center", ha="left" if c >= 0 else "right", fontsize=8)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    _style(ax, "balanced-accuracy points lost by switching the axis off", "",
           "Positive means the axis earns its keep; at or below zero means it does not")
    fig.tight_layout()
    out = REPORTS / "fig_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    transfer = _load("transfer")
    upper = _load("real_upper_bound")
    baselines = _load("baselines")
    budget = _load("real_budget")
    fine_tuned = _load("fine_tuned")
    ablation = _load("ablation")

    written = []
    if transfer and baselines:
        written.append(transfer_figure(transfer, upper, baselines))
    if transfer and budget:
        written.append(budget_figure(budget, fine_tuned, transfer, upper))
    if ablation:
        written.append(ablation_figure(ablation))
    if not written:
        print("nothing to draw - run the studies first")
        return
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
