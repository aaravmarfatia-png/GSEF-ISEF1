"""Poster charts drawn from real project data.

    python visuals/make_charts.py training/spirulina training/chlorella

Both folders are the de-duplicated training sets (tools/dedup_split.py and
tools/prepare_chlorella.py), so each photo and its labels are counted once.

1. training_data.png/.pdf: both species' training sets (photos, split, labelled
   cells). The Chlorella set is the one made by tools/prepare_chlorella.py.
2. spirulina_dataset.png/.pdf: what the labelled Spirulina training set
   looks like, and why the model uses rotated boxes.
3. system_validation.png/.pdf: the alert-threshold test and the display
   smoothness test, run on the real scanner code (simulated stage, sample video).

Results charts (model vs. manual counts) come from analysis/analyze.py once
real counts are recorded.
"""

import glob
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
OKAY, CRITICAL = "#0ca30c", "#d03b3b"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK_2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def style(ax, title, xlabel, ylabel, letter):
    ax.set_title(f"{letter}   {title}", loc="left", color=INK, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def note(ax, text, x=0.98, y=0.95, ha="right"):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="top", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def read_dataset(folder):
    """One row per labelled filament, plus labels-per-image counts, from a Roboflow OBB export."""
    filaments, per_image, sizes, splits = [], [], {}, {}
    for split in ("train", "valid", "test"):
        images = sorted(glob.glob(os.path.join(folder, split, "images", "*")))
        splits[split] = len(images)
        for image in images:
            w, h = Image.open(image).size
            sizes[(w, h)] = sizes.get((w, h), 0) + 1
            label = os.path.join(folder, split, "labels", os.path.splitext(os.path.basename(image))[0] + ".txt")
            count = 0
            if os.path.exists(label):
                with open(label) as fh:
                    for line in fh:
                        values = line.split()
                        if len(values) < 9:
                            continue
                        pts = (np.array(values[1:], float).reshape(-1, 2) * [w, h]).astype(np.float32)
                        (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
                        corners = cv2.boxPoints(((cx, cy), (rw, rh), angle))
                        upright = np.ptp(corners[:, 0]) * np.ptp(corners[:, 1])
                        long_side, short_side = max(rw, rh), max(min(rw, rh), 1e-6)
                        filaments.append({
                            "elongation": long_side / short_side,
                            "fill": (rw * rh) / upright if upright else 1.0,
                            "angle": (angle if rw >= rh else angle + 90) % 180,
                        })
                        count += 1
            per_image.append(count)
    return filaments, np.array(per_image), sizes, splits


def dataset_chart(folder):
    filaments, per_image, sizes, splits = read_dataset(folder)
    elong = np.array([f["elongation"] for f in filaments])
    fill = np.array([f["fill"] for f in filaments]) * 100
    angle = np.array([f["angle"] for f in filaments])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.suptitle(f"Spirulina training data: {len(per_image)} microscope photos, "
                 f"{len(filaments):,} labelled filaments", x=0.04, ha="left", fontsize=18,
                 fontweight="bold", color=INK)
    size_text = ", ".join(f"{n} at {w}×{h}" for (w, h), n in sorted(sizes.items(), key=lambda kv: -kv[1]))
    fig.text(0.04, 0.925, f"Rotated-box labels, one copy of each photo. Split: {splits['train']} training / "
             f"{splits['valid']} validation / {splits['test']} test images. Image sizes: {size_text}.",
             fontsize=12, color=INK_2)

    ax = axes[0, 0]
    style(ax, "Filaments per image", "Labelled filaments in the image", "Images", "A")
    ax.hist(per_image, bins=np.arange(0, per_image.max() + 2) - 0.5, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.axvline(np.median(per_image), color=INK, linewidth=1.6, linestyle="--")
    note(ax, f"median {np.median(per_image):.0f} per image\nrange {per_image.min()}–{per_image.max()}")

    ax = axes[0, 1]
    style(ax, "Filaments point in every direction", "Orientation of the filament's long axis (degrees)",
          "Filaments", "B")
    ax.hist(angle, bins=np.arange(0, 181, 15), color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.axhline(len(angle) / 12, color=INK, linewidth=1.4, linestyle="--")
    ax.set_xticks(range(0, 181, 30))
    ax.set_ylim(0, max(np.histogram(angle, bins=np.arange(0, 181, 15))[0]) * 1.32)
    note(ax, "dashed line: a perfectly even spread. No preferred\ndirection, so upright boxes can't fit them well",
         x=0.02, ha="left", y=0.98)

    ax = axes[1, 0]
    style(ax, "Filaments are long and thin", "Length ÷ width of the labelled box", "Filaments", "C")
    bins = np.logspace(0, np.log10(max(elong.max(), 60)), 30)
    ax.hist(elong, bins=bins, color=AQUA, edgecolor=SURFACE, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.axvline(np.median(elong), color=INK, linewidth=1.6, linestyle="--")
    q1, q3 = np.percentile(elong, [25, 75])
    note(ax, f"median {np.median(elong):.0f} : 1\nmiddle half {q1:.0f}–{q3:.0f} : 1", x=0.02, ha="left")

    ax = axes[1, 1]
    style(ax, "Why rotated boxes: upright boxes are mostly empty",
          "Share of an upright box covered by the filament's rotated box (%)", "Filaments", "D")
    ax.hist(fill, bins=np.arange(0, 101, 5), color=ORANGE, edgecolor=SURFACE, linewidth=1)
    ax.axvline(np.median(fill), color=INK, linewidth=1.6, linestyle="--")
    note(ax, f"median {np.median(fill):.0f}%: an upright box around a\ntypical filament is "
             f"{100 - np.median(fill):.0f}% background")

    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.9), h_pad=3, w_pad=3)
    save(fig, "spirulina_dataset")
    return {"filaments": len(filaments), "median_per_image": float(np.median(per_image)),
            "median_elongation": float(np.median(elong)), "median_fill": float(np.median(fill))}


def validation_chart():
    from bioscan.alerts import DryRunNotifier
    from bioscan.detector import StubDetector
    from bioscan.screen_test import check_alerts, check_smoothness

    video = os.path.join(ROOT, "samples", "sample_field.mp4")
    out_dir = os.path.join(ROOT, "results")
    alerts = check_alerts(video, DryRunNotifier(log_path=None), results_dir=out_dir)
    smooth = check_smoothness(video, StubDetector(), seconds=20, results_dir=out_dir, return_gaps=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle("Software validation: alert threshold and live display", x=0.04, ha="left", fontsize=18,
                 fontweight="bold", color=INK)
    fig.text(0.04, 0.885, "Run on the real scanner code with a simulated stage and the synthetic sample video; "
             "repeat on the Raspberry Pi with the trained models.", fontsize=12, color=INK_2)

    rows = [r for r in alerts["rows"] if r["target"] + r["contaminant"] > 0]
    labels = [f"{r['contaminant']} C / {r['target'] + r['contaminant']} cells" for r in rows]
    y = np.arange(len(rows))[::-1]
    style(ax1, "Alert fires exactly at 2 %", "Contamination in the test pass (%)", "", "A")
    ax1.axvspan(0, 2, color=OKAY, alpha=0.08, linewidth=0)
    ax1.axvspan(2, 3.6, color=CRITICAL, alpha=0.08, linewidth=0)
    ax1.axvline(2, color=INK, linewidth=1.6)
    ax1.set_ylim(-0.6, len(rows) + 0.2)
    ax1.text(2.03, len(rows) - 0.25, "2 % limit", fontsize=11, color=INK, va="center", fontweight="bold")
    for yi, r in zip(y, rows):
        fired = r["alert_fired"]
        ax1.scatter(r["contamination_pct"], yi, s=140, zorder=3, marker="o" if fired else "s",
                    facecolor=CRITICAL if fired else SURFACE, edgecolor=CRITICAL if fired else OKAY, linewidth=2)
        ax1.text(3.55, yi, "alert" if fired else "no alert", ha="right", va="center", fontsize=11,
                 color=CRITICAL if fired else "#075f07", fontweight="bold")
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0.8, 3.6)
    ax1.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax1.grid(False, axis="y")
    correct = sum(r["ok"] for r in alerts["rows"])
    ax1.scatter([], [], s=110, marker="o", facecolor=CRITICAL, edgecolor=CRITICAL, label="alert sent")
    ax1.scatter([], [], s=110, marker="s", facecolor=SURFACE, edgecolor=OKAY, linewidth=2, label="no alert")
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.01, -0.13), ncols=2, frameon=False, fontsize=11)
    ax1.text(0, -0.31, f"{correct} of {len(alerts['rows'])} test passes correct, including an empty slide "
             "(reads \"no cells\", never alerts)", transform=ax1.transAxes, fontsize=11, color=INK)

    gaps = np.array(smooth["gaps"]) * 1000
    target = 1000 / smooth["target_fps"]
    style(ax2, "Live video stays smooth during a scan", "Time between display updates (ms)", "Updates", "B")
    lo, hi = min(40, gaps.min() - 5), max(100, gaps.max() + 5)
    ax2.hist(gaps, bins=np.arange(lo, hi + 2, 2), color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax2.set_xlim(lo, hi)
    ax2.axvline(target, color=INK, linewidth=1.6, linestyle="--")
    ax2.text(target - 1.5, ax2.get_ylim()[1] * 0.97, f"target\n{target:.0f} ms\n({smooth['target_fps']:.0f} fps)",
             fontsize=11, color=INK, va="top", ha="right")
    ax2.text(0, -0.2, f"{smooth['display_fps']:.1f} fps over {len(gaps) + 1} updates\n"
             f"95% of gaps under {smooth['p95_gap_ms']:.0f} ms, longest {smooth['max_gap_ms']:.0f} ms",
             transform=ax2.transAxes, fontsize=11, color=INK, va="top", linespacing=1.4)

    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.88), w_pad=5)
    save(fig, "system_validation")
    return {"correct": correct, "cases": len(alerts["rows"]), "fps": smooth["display_fps"],
            "p95": smooth["p95_gap_ms"], "max": smooth["max_gap_ms"]}


def split_counts(folder):
    """{split: [labelled objects per image]} for a YOLO folder with train/valid/test."""
    out = {}
    for split in ("train", "valid", "test"):
        per_image = []
        for image in sorted(glob.glob(os.path.join(folder, split, "images", "*"))):
            label = os.path.join(folder, split, "labels", os.path.splitext(os.path.basename(image))[0] + ".txt")
            n = 0
            if os.path.exists(label):
                with open(label) as fh:
                    n = sum(1 for line in fh if len(line.split()) >= 5)
            per_image.append(n)
        out[split] = per_image
    return out


def training_data_chart(spirulina_folder, chlorella_folder):
    species = [("Spirulina", split_counts(spirulina_folder), AQUA, "filaments"),
               ("Chlorella vulgaris", split_counts(chlorella_folder), ORANGE, "cells")]
    totals = {name: sum(len(v) for v in counts.values()) for name, counts, _, _ in species}
    split_totals = {split: sum(len(counts[split]) for _, counts, _, _ in species) for split in ("train", "valid", "test")}
    all_images = sum(totals.values())

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.25, 1.1, 0.85]})
    fig.suptitle(f"Training data: {all_images:,} microscope photos of the two species", x=0.035, ha="left",
                 fontsize=20, fontweight="bold", color=INK)
    fig.text(0.035, 0.875, f"Split for training / validation / testing: {split_totals['train']} / "
             f"{split_totals['valid']} / {split_totals['test']} photos "
             f"({100 * split_totals['train'] / all_images:.0f} / {100 * split_totals['valid'] / all_images:.0f} / "
             f"{100 * split_totals['test'] / all_images:.0f} %). Spirulina labelled with rotated boxes, Chlorella with boxes.",
             fontsize=12, color=INK_2)

    # A: photos per species, by split (one hue, darker = more data)
    ax = axes[0]
    style(ax, "Photos per species", "Photos", "", "A")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.grid(False, axis="y")
    shades = {"train": BLUE, "valid": "#6da7ec", "test": "#b7d3f6"}
    names = [name for name, _, _, _ in species]
    left = np.zeros(len(species))
    for split, label in (("train", "training"), ("valid", "validation"), ("test", "testing")):
        widths = np.array([len(counts[split]) for _, counts, _, _ in species])
        ax.barh(names, widths, left=left, color=shades[split], edgecolor=SURFACE, linewidth=2, height=0.55,
                label=label)
        for i, w in enumerate(widths):
            if w >= 40:
                ax.text(left[i] + w / 2, i, str(w), ha="center", va="center", fontsize=11,
                        color="white" if split == "train" else INK)
        left += widths
    for i, name in enumerate(names):
        ax.text(left[i] + 8, i, f"{totals[name]} photos", va="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.set_xlim(0, max(left) * 1.38)
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=12.5, colors=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncols=3, frameon=False, fontsize=11)

    # B: labelled objects per photo for each species
    ax = axes[1]
    style(ax, "Labelled cells per photo", "Labelled cells (Spirulina: filaments) in the photo", "Photos", "B")
    per_photo = {name: np.concatenate([np.array(v) for v in counts.values()]) for name, counts, _, _ in species}
    top = int(np.percentile(np.concatenate(list(per_photo.values())), 98)) + 2
    bins = np.arange(0, top + 2, 2)
    for name, _, color, _ in species:
        ax.hist(np.clip(per_photo[name], 0, top), bins=bins, histtype="step", linewidth=2.4, color=color,
                label=name)
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    text = "\n".join(f"{name}: median {np.median(per_photo[name]):.0f}" for name, _, _, _ in species)
    ax.text(0.98, 0.72, text, transform=ax.transAxes, ha="right", va="top", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))
    ax.text(0, -0.24, f"Photos with more than {top} are grouped at the right edge.", transform=ax.transAxes,
            fontsize=11, color=INK_2, va="top")

    # C: total labelled objects
    ax = axes[2]
    style(ax, "Labelled objects", "", "Labelled objects", "C")
    objects = [int(per_photo[name].sum()) for name in names]
    ax.bar([n.replace(" ", "\n") for n in names], objects, color=[c for _, _, c, _ in species], width=0.55)
    for i, (v, (_, _, _, kind)) in enumerate(zip(objects, species)):
        ax.text(i, v + max(objects) * 0.02, f"{v:,}\n{kind}", ha="center", va="bottom", fontsize=12.5,
                fontweight="bold", color=INK)
    ax.set_ylim(0, max(objects) * 1.28)
    ax.tick_params(axis="x", labelsize=12, colors=INK)

    fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.85), w_pad=4)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"training_data.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return {"images": totals, "split": split_totals,
            "objects": dict(zip(names, objects)),
            "median_per_photo": {n: float(np.median(per_photo[n])) for n in names}}


if __name__ == "__main__":
    # The de-duplicated training sets from tools/dedup_split.py and tools/prepare_chlorella.py
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "training", "spirulina")
    chlorella = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "training", "chlorella")
    if os.path.isdir(chlorella):
        print("training data:", training_data_chart(folder, chlorella))
    else:
        print(f"skipping the two-species chart: no {chlorella} (run tools/prepare_chlorella.py first)")
    print("dataset:", dataset_chart(folder))
    print("validation:", validation_chart())
