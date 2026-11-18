"""Manual vs. automated counts on the held-out test photos.

    python visuals/make_model_charts.py

Reads results/model_eval_counts.csv and results/model_eval_summary.json
(written by training/evaluate.py) and draws manual_vs_model.png/.pdf. Every
point is a real test photo the model never trained on.
"""

import csv
import json
import os
import sys

import numpy as np
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_charts import AQUA, GRID, HERE, INK, INK_2, ORANGE, ROOT, SURFACE, plt  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
COLORS = {"Spirulina": AQUA, "Chlorella vulgaris": ORANGE}
UNITS = {"Spirulina": "filaments", "Chlorella vulgaris": "cells"}


def load():
    with open(os.path.join(RESULTS, "model_eval_counts.csv")) as fh:
        rows = list(csv.DictReader(fh))
    with open(os.path.join(RESULTS, "model_eval_summary.json")) as fh:
        summaries = {s["species"]: s for s in json.load(fh)}
    return rows, summaries


def main():
    rows, summaries = load()
    species = [s for s in ("Spirulina", "Chlorella vulgaris") if s in summaries]
    fig, axes = plt.subplots(1, len(species), figsize=(7.2 * len(species), 7.2), squeeze=False)
    fig.suptitle("Manual vs. automated counts on test photos the model never saw", x=0.03, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    fig.text(0.03, 0.905, "YOLOv8n (pretrained start, fine-tuned on this project's photos in Colab, 100 epochs). "
             "Each dot is one test photo.", fontsize=12, color=INK_2)

    for ax, name in zip(axes[0], species):
        s = summaries[name]
        pts = [(int(r["manual"]), int(r["model"])) for r in rows if r["species"] == name]
        manual = np.array([p[0] for p in pts], float)
        model = np.array([p[1] for p in pts], float)
        top = max(manual.max(), model.max()) * 1.08 + 1
        ax.plot([0, top], [0, top], color=INK_2, linewidth=1.2, linestyle="--", label="perfect agreement")
        ax.scatter(manual, model, s=55, color=COLORS[name], edgecolor=SURFACE, linewidth=1.2, zorder=3,
                   label="test photo")
        if len(pts) >= 3 and np.ptp(manual) > 0:
            slope, intercept = np.polyfit(manual, model, 1)
            r2 = np.corrcoef(manual, model)[0, 1] ** 2
            ax.plot([0, top], [intercept, intercept + slope * top], color=INK, linewidth=1.8,
                    label=f"fit: y = {slope:.2f}x {'-' if intercept < 0 else '+'} {abs(intercept):.1f}, r² = {r2:.2f}")
        mae = float(np.mean(np.abs(model - manual)))
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(f"{name}", loc="left", color=INK, fontweight="bold", pad=10)
        ax.set_xlabel(f"Manual count ({UNITS[name]} labelled in the photo)")
        ax.set_ylabel(f"Automated count (model, confidence ≥ {s['conf']:.2f})")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=10.5)
        ax.text(0.98, 0.03,
                f"{s['test_photos']} test photos\n"
                f"total: {s['manual_total']} manual, {s['model_total']} model\n"
                f"mean absolute difference: {mae:.1f} per photo\n"
                f"test mAP50: {100 * s['mAP50']:.1f} %  (mAP50-95: {100 * s['mAP50_95']:.1f} %)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=11, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=SURFACE, edgecolor=GRID))

    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.88), w_pad=4)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"manual_vs_model.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("Wrote manual_vs_model.png and .pdf")


if __name__ == "__main__":
    main()
