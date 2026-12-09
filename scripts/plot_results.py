"""Plot the learning curve (cross-validation) and the per-entity test F1.

Reads reports/cv_results.json and reports/test_results.json; writes
reports/figures/learning_curve.png and reports/figures/test_f1_by_entity.png.

Usage: uv run python scripts/plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
BETO, OWN, RULES = "#257de0", "#f47230", "#9e9e9e"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
TYPES = ["ENTIDAD", "INSTR", "MONTO", "TASA", "PLAZO", "micro"]


def _style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2)
    ax.set_ylim(0, 1)


def learning_curve(cv: dict) -> None:
    curve = cv["learning_curve"]
    fractions = sorted(curve["beto_probe"], key=float)
    x = [100 * float(f) for f in fractions]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    _style(ax)
    for key, color, label in (
        ("beto_probe", BETO, "BETO + LR"),
        ("mini_transformer", OWN, "Mini-Transformer"),
    ):
        y = [curve[key][f] for f in fractions]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7)
        ax.annotate(
            f"{label}  {y[-1]:.2f}",
            (x[-1], y[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    rules = cv["summary"]["rules"]["micro_f1_mean"]
    ax.axhline(rules, color=RULES, linewidth=1.5, linestyle="--")
    ax.annotate(
        f"Rules (all data)  {rules:.2f}",
        (x[0], rules),
        xytext=(0, 6),
        textcoords="offset points",
        color=TEXT_2,
        fontsize=9,
    )
    ax.set_xticks(x, [f"{v:.0f}%" for v in x])
    ax.set_xlim(x[0] - 5, x[-1] + 30)
    ax.set_xlabel("Share of training documents in each fold", color=TEXT_2)
    ax.set_ylabel("Entity micro F1 (5-fold CV, 3 seeds)", color=TEXT_2)
    ax.set_title("Learning curve: frozen pre-training vs. training from scratch", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "learning_curve.png")
    plt.close(fig)


def test_bars(test: dict) -> None:
    reports = {key: test[key]["report"] for key in ("rules", "own", "beto")}
    series = (
        ("rules", RULES, "Rules"),
        ("own", OWN, "Mini-Transformer"),
        ("beto", BETO, "BETO + LR"),
    )
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    for i, (key, color, label) in enumerate(series):
        xs = [t + (i - 1) * width for t in range(len(TYPES))]
        ys = [reports[key][t]["f1"] for t in TYPES]
        ax.bar(xs, ys, width=width, color=color, label=label, edgecolor="white", linewidth=2)
        ax.annotate(
            f"{ys[-1]:.2f}",
            (xs[-1], ys[-1]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            color=TEXT,
            fontsize=8,
        )
    support = {t: reports["beto"][t]["support"] for t in TYPES}
    ax.set_xticks(
        range(len(TYPES)), [f"{t}\n(n={support[t]})" for t in TYPES], color=TEXT_2, fontsize=9
    )
    ax.set_ylabel("Entity F1 on the test set", color=TEXT_2)
    ax.set_title("Test set: F1 per entity type", color=TEXT)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(FIGURES / "test_f1_by_entity.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    reports = ROOT / "reports"
    learning_curve(json.loads((reports / "cv_results.json").read_text()))
    test_bars(json.loads((reports / "test_results.json").read_text()))
    print("wrote reports/figures/learning_curve.png and test_f1_by_entity.png")


if __name__ == "__main__":
    main()
