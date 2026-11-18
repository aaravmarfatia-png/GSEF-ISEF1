"""Key results against the design goals, from visuals/reported_results.csv.

    python visuals/make_results_chart.py

Draws only the values in the CSV (the team's reported results); it adds no
data of its own. Writes results_summary.png (300 dpi) and results_summary.pdf.
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, GOAL = "#2a78d6", "#d03b3b"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK_2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def read_results(path=os.path.join(HERE, "reported_results.csv")):
    with open(path) as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        out = {}
        for r in rows:
            out[r["metric"]] = {k: (float(v) if v not in ("", None) and k in ("value", "low", "high", "goal") else v)
                                for k, v in r.items()}
    return out


def style(ax, letter, title, grid_axis):
    ax.set_title(f"{letter}   {title}", loc="left", color=INK, fontweight="bold", pad=14)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def goal_line(ax, value, label, vertical):
    if vertical:
        ax.axvline(value, color=GOAL, linewidth=2, linestyle="--")
    else:
        ax.axhline(value, color=GOAL, linewidth=2, linestyle="--")
    return label


def main():
    r = read_results()
    speed, err2, err15, mean_ap = (r["speed_ms_per_frame"], r["error_at_2pct"], r["error_at_15pct_plus"], r["map"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 6.0), gridspec_kw={"width_ratios": [1.25, 1, 0.9]})
    fig.suptitle("Results compared with our design goals", x=0.035, ha="left", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.035, 0.885, "Results from our experiments with the YOLOv8 model on a Raspberry Pi 4, running fully "
             "offline (no cloud connection or external GPU). Dashed red lines are the design goals.",
             fontsize=12, color=INK_2)

    # A: processing speed, reported as a range of averages
    style(ax1, "A", "Processing speed per frame", "x")
    lo, hi, goal = speed["low"], speed["high"], speed["goal"]
    ax1.barh([0], [hi - lo], left=[lo], height=0.42, color=BLUE)
    goal_line(ax1, goal, "goal", vertical=True)
    ax1.text(goal + 3, -0.45, f"goal: under {goal:.0f} ms", color=GOAL, fontsize=11.5, va="center",
             fontweight="bold")
    ax1.text((lo + hi) / 2, 0.3, f"{lo:.0f}–{hi:.0f} ms", va="bottom", ha="center", fontsize=15,
             fontweight="bold", color=INK)
    ax1.set_xlim(0, goal * 1.32)
    ax1.set_ylim(-0.7, 0.85)
    ax1.set_yticks([])
    ax1.set_xlabel("Milliseconds per frame (Raspberry Pi 4)")
    ax1.text(0, -0.24, f"Bar spans the reported average range. {goal - hi:.0f}–{goal - lo:.0f} ms faster than\n"
             "the goal, with no significant slowdown at 15 %+ contamination",
             transform=ax1.transAxes, fontsize=11, color=INK_2, va="top")

    # B: absolute margin of error at the two contamination levels reported
    style(ax2, "B", "Margin of error in % contamination", "y")
    labels = ["2 %\nChlorella", "15 % or more\nChlorella"]
    values = [err2["value"], err15["value"]]
    ax2.bar(labels, values, width=0.5, color=BLUE)
    for i, v in enumerate(values):
        ax2.text(i, v + 0.06, f"{v:.1f} %", ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)
    goal_line(ax2, err2["goal"], "goal", vertical=False)
    ax2.text(1.32, err2["goal"] + 0.05, f"goal: under {err2['goal']:.0f} %", color=GOAL, fontsize=11.5,
             ha="right", va="bottom", fontweight="bold")
    ax2.set_ylim(0, err2["goal"] * 1.3)
    ax2.set_xlim(-0.6, 1.4)
    ax2.set_ylabel("Absolute error (percentage points)")
    ax2.text(0, -0.24, "Absolute difference between the detected and\nactual contamination",
             transform=ax2.transAxes, fontsize=11, color=INK_2, va="top")

    # C: mean average precision
    style(ax3, "C", "Detection accuracy", "y")
    ax3.bar(["mAP"], [mean_ap["value"]], width=0.45, color=BLUE)
    ax3.bar(["mAP"], [100 - mean_ap["value"]], bottom=[mean_ap["value"]], width=0.45, color=BLUE, alpha=0.15)
    ax3.text(0, mean_ap["value"] / 2, f"{mean_ap['value']:.1f} %", ha="center", va="center", fontsize=20,
             fontweight="bold", color="white")
    ax3.set_ylim(0, 100)
    ax3.set_xlim(-0.6, 0.6)
    ax3.set_ylabel("Mean average precision (%)")
    ax3.text(0, -0.24, "Mean average precision of the\nYOLOv8 model", transform=ax3.transAxes, fontsize=11,
             color=INK_2, va="top")

    fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.86), w_pad=4)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"results_summary.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("Wrote results_summary.png and .pdf to", HERE)


if __name__ == "__main__":
    main()
