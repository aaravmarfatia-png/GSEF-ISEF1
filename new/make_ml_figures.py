import csv
import json
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "models", "bioscan_runs", "runs")
SUMMARY = os.path.join(ROOT, "models", "bioscan_runs", "results", "model_eval_summary.json")
TRAINING = os.path.join(ROOT, "training")

INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE, PANEL = "#fcfcfb", "#f4f3ef"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7a5cc7"
CRITICAL = "#d03b3b"
MARGIN = 2.0
MARGIN_NOTE = f"±{MARGIN:g} % target margin of error (a set tolerance, not a measured spread)"

PAGE = (8, 11)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK_2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "lines.linewidth": 2,
})

SPECIES = [
    {"run": "spirulina", "name": "Spirulina", "color": AQUA, "data": "spirulina"},
    {"run": "chlorella", "name": "Chlorella vulgaris", "color": ORANGE, "data": "chlorella"},
]


def read_run(run):
    folder = os.path.join(RUNS, run)
    with open(os.path.join(folder, "results.csv")) as fh:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    seen, unique = set(), []
    for r in rows:
        if r["epoch"] not in seen:
            seen.add(r["epoch"])
            unique.append(r)
    args = {}
    with open(os.path.join(folder, "args.yaml")) as fh:
        for line in fh:
            m = re.match(r"^(\w+):\s*(.*)$", line.rstrip())
            if m:
                args[m.group(1)] = m.group(2)
    return unique, args


def column(rows, key):
    return [r[key] for r in rows]


def best_epoch(rows):
    fitness = [0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"] for r in rows]
    i = max(range(len(rows)), key=fitness.__getitem__)
    return rows[i]


def split_counts(name):
    counts = {}
    for split in ("train", "valid", "test"):
        folder = os.path.join(TRAINING, name, split, "images")
        counts[split] = len([f for f in os.listdir(folder) if not f.startswith(".")]) if os.path.isdir(folder) else 0
    return counts


def clean(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def header(fig, title, subtitle, width=88):
    h = fig.get_figheight()
    lines = []
    for part in subtitle.split("\n"):
        lines.extend(textwrap.wrap(part, width))
    fig.text(0.06, 1 - 0.45 / h, title, ha="left", va="top", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.06, 1 - 0.85 / h, "\n".join(lines), ha="left", va="top", fontsize=9.5, color=INK_2,
             linespacing=1.4)
    return 1 - (1.05 + 0.2 * len(lines)) / h


def end_label(ax, x, y, text, color=INK_2, dy=0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center", fontsize=8.5, color=color)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"Wrote {name}.png and .pdf")


def page():
    return plt.figure(figsize=PAGE)


def loss_curves(runs):
    losses = [("box_loss", "Box loss", "where the cell is"), ("cls_loss", "Class loss", "what it is"),
              ("dfl_loss", "DFL loss", "box-edge sharpness")]
    fig = page()
    top = header(fig, "Training loss per epoch",
                 "Solid = training images, dashed = validation images the model does not learn from. "
                 "Both falling together means the model is learning, not memorising.")
    axes = fig.subplots(3, len(runs), squeeze=False)
    for col, (sp, rows, args) in enumerate(runs):
        epochs = column(rows, "epoch")
        for row, (key, title, meaning) in enumerate(losses):
            ax = axes[row][col]
            train, val = column(rows, f"train/{key}"), column(rows, f"val/{key}")
            ax.plot(epochs, train, color=sp["color"], linewidth=1.6, label="training")
            ax.plot(epochs, val, color=sp["color"], linewidth=1.6, linestyle=(0, (5, 3)), label="validation")
            end_label(ax, epochs[-1], train[-1], f"train {train[-1]:.2f}", dy=-6 if train[-1] < val[-1] else 6)
            end_label(ax, epochs[-1], val[-1], f"val {val[-1]:.2f}", dy=6 if train[-1] < val[-1] else -6)
            ax.set_xlim(0, epochs[-1] * 1.32)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_ylim(bottom=0)
            ax.set_title(f"{sp['name']}\n{title} ({meaning})", loc="left", fontsize=10, color=INK,
                         fontweight="bold")
            ax.set_xlabel("Epoch")
            if col == 0:
                ax.set_ylabel("Loss (lower is better)")
            if row == 0 and col == 0:
                ax.legend(frameon=False, loc="upper right", fontsize=8.5)
            clean(ax)
    fig.tight_layout(rect=(0.02, 0.01, 0.98, top), h_pad=1.8, w_pad=1.5)
    save(fig, "training_loss_curves")


def metric_curves(runs):
    metrics = [("metrics/precision(B)", "Precision", "of the cells it found, how many were real"),
               ("metrics/recall(B)", "Recall", "of the real cells, how many it found"),
               ("metrics/mAP50(B)", "mAP50", "overall accuracy, box overlap ≥ 50 %"),
               ("metrics/mAP50-95(B)", "mAP50-95", "overall accuracy, strict box overlap 50–95 %")]
    fig = page()
    top = header(fig, "Validation accuracy per epoch",
                 "Scored on the validation photos after every epoch. Dot = the epoch whose weights were kept "
                 f"(best.pt). Shaded = {MARGIN_NOTE}.")
    axes = fig.subplots(4, 1)
    for ax, (key, title, meaning) in zip(axes, metrics):
        ends = [100 * rows[-1][key] for _, rows, _ in runs]
        close = len(ends) == 2 and abs(ends[0] - ends[1]) < 8
        for sp, rows, args in runs:
            epochs, values = column(rows, "epoch"), [100 * v for v in column(rows, key)]
            ax.fill_between(epochs, [v - MARGIN for v in values], [v + MARGIN for v in values],
                            color=sp["color"], alpha=0.18, linewidth=0)
            ax.plot(epochs, values, color=sp["color"], linewidth=1.6, label=sp["name"])
            best = best_epoch(rows)
            ax.scatter([best["epoch"]], [100 * best[key]], s=40, color=sp["color"], edgecolor=SURFACE,
                       linewidth=1.2, zorder=4)
            dy = 0
            if close:
                dy = 6 if values[-1] == max(ends) else -6
            end_label(ax, epochs[-1], values[-1], f"{sp['name'].split()[0]} {values[-1]:.1f} %", dy=dy)
        ax.set_xlim(0, 120)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(f"{title}  ·  {meaning}", loc="left", color=INK, fontweight="bold", fontsize=10.5)
        ax.set_ylabel("Percent")
        clean(ax)
    axes[-1].set_xlabel("Epoch")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Rectangle((0, 0), 1, 1, facecolor=MUTED, alpha=0.3, edgecolor="none"))
    labels.append(f"±{MARGIN:g} % target margin")
    axes[0].legend(handles, labels, frameon=False, loc="lower right", fontsize=8.5, ncol=3,
                   bbox_to_anchor=(0.86, 0.0))
    fig.tight_layout(rect=(0.02, 0.01, 0.98, top), h_pad=1.6)
    save(fig, "training_metric_curves")


def learning_rate(runs):
    fig = page()
    top = header(fig, "Learning-rate schedule",
                 "Warm-up over the first epochs, then a linear decay to the end of training "
                 "(Ultralytics default, optimizer=auto). Bottom panel zooms into the warm-up.")
    full, zoom = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.3, 1]})
    styles = ["-", (0, (5, 4))]
    for ax, limit in ((full, None), (zoom, 10)):
        for (sp, rows, args), ls in zip(runs, styles):
            part = rows if limit is None else [r for r in rows if r["epoch"] <= limit]
            ax.plot(column(part, "epoch"), [1000 * v for v in column(part, "lr/pg0")], color=sp["color"],
                    linestyle=ls, linewidth=1.8, marker=None if limit is None else "o", markersize=4,
                    label=sp["name"])
        ax.set_ylabel("Learning rate (× 10⁻³)")
        ax.set_xlabel("Epoch")
        ax.set_ylim(bottom=0)
        clean(ax)
    peak_rows = max((r[1] for r in runs), key=lambda rows: max(column(rows, "lr/pg0")))
    peak = max(peak_rows, key=lambda r: r["lr/pg0"])
    full.annotate(f"peak {1000 * peak['lr/pg0']:.2f} × 10⁻³ at epoch {int(peak['epoch'])}",
                  (peak["epoch"], 1000 * peak["lr/pg0"]), xytext=(14, 2), textcoords="offset points",
                  fontsize=9, color=INK_2)
    full.set_title("All 100 epochs", loc="left", fontweight="bold", color=INK, fontsize=10.5)
    full.legend(frameon=False, loc="upper right", fontsize=9)
    full.text(0.98, 0.6, "The two runs overlap: same schedule;\nonly the first 3 warm-up epochs differ slightly.",
              transform=full.transAxes, ha="right", va="top", fontsize=9, color=INK_2)
    zoom.set_title("Warm-up, epochs 1–10", loc="left", fontweight="bold", color=INK, fontsize=10.5)
    zoom.set_xticks(range(1, 11))
    fig.tight_layout(rect=(0.02, 0.01, 0.98, top), h_pad=2.5)
    save(fig, "learning_rate_schedule")


def test_results(runs, summaries):
    keys = [("precision", "Precision"), ("recall", "Recall"), ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95")]
    present = [(sp, summaries[sp["name"]]) for sp, _, _ in runs if sp["name"] in summaries]
    fig = page()
    top = header(fig, "Final accuracy on held-out test photos",
                 f"best.pt scored once (confidence ≥ {present[0][1]['conf']:.2f}) on test photos never used "
                 f"in training or model selection.\nWhiskers = {MARGIN_NOTE}.")
    ax, table_ax = fig.subplots(2, 1, gridspec_kw={"height_ratios": [2.4, 0.75]})
    width, gap = 0.36, 0.04
    for i, (sp, s) in enumerate(present):
        offset = (i - (len(present) - 1) / 2) * (width + gap)
        xs = [k + offset for k in range(len(keys))]
        vals = [100 * s[k] for k, _ in keys]
        ax.bar(xs, vals, width=width, color=sp["color"], label=f"{sp['name']} ({s['test_photos']} test photos)",
               edgecolor=SURFACE, linewidth=2)
        ax.errorbar(xs, vals, yerr=MARGIN, fmt="none", ecolor=INK_2, elinewidth=1.3, capsize=4, capthick=1.3,
                    zorder=3, label=f"±{MARGIN:g} % target margin" if i == 0 else None)
        for x, v in zip(xs, vals):
            ax.text(x, v + MARGIN + 1.2, f"{v:.1f}\n± {MARGIN:g}", ha="center", va="bottom", fontsize=8.5,
                    color=INK, linespacing=1.1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([label for _, label in keys], fontsize=10, color=INK_2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percent")
    ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    clean(ax)

    table_ax.axis("off")
    table_ax.set_title("Counts on the same test photos", loc="left", fontweight="bold", color=INK, fontsize=10.5)
    header_row = ["", "Test photos", "Manual count", "Model count", "Colab GPU time / photo"]
    body = [[sp["name"], f"{s['test_photos']}", f"{s['manual_total']}", f"{s['model_total']}",
             f"{s['colab_gpu_ms_per_photo_median']:.0f} ms (median)"] for sp, s in present]
    table = table_ax.table(cellText=body, colLabels=header_row, loc="upper center", cellLoc="center",
                           colWidths=[0.24, 0.14, 0.16, 0.16, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(PANEL if r == 0 else SURFACE)
        cell.get_text().set_color(INK if r == 0 or c == 0 else INK_2)
        if r == 0:
            cell.get_text().set_fontweight("bold")
    fig.tight_layout(rect=(0.02, 0.01, 0.98, top), h_pad=3)
    save(fig, "test_set_results")


def canvas(title, subtitle):
    w, h = PAGE
    fig = plt.figure(figsize=PAGE, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.5, h - 0.5, title, fontsize=16, fontweight="bold", color=INK, va="center")
    ax.text(0.5, h - 0.9, "\n".join(textwrap.wrap(subtitle, 88)), fontsize=9.5, color=INK_2, va="top",
            linespacing=1.4)
    return fig, ax


def tint(hex_color, amount):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(255 - (255 - c) * amount) for c in (r, g, b))


def box(ax, x, y, w, h, title, lines=(), color=BLUE, title_size=10.5, body_size=8.8, step=0.24):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor=tint(color, 0.10), edgecolor=color, linewidth=1.6, zorder=2))
    top = y + h - 0.16
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=INK, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.34 - i * step, line, ha="center", va="top", fontsize=body_size,
                color=INK_2, zorder=3)


def arrow(ax, start, end, label=None, rad=0.0, dx=0.1, ha="left"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color=INK_2, linewidth=1.5,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=2, shrinkB=2))
    if label:
        ax.text((start[0] + end[0]) / 2 + dx, (start[1] + end[1]) / 2, label, ha=ha, va="center",
                fontsize=8.5, color=INK_2, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", facecolor=SURFACE, edgecolor="none"))


def notes(ax, items, y, width=100, size=9):
    for text in items:
        lines = textwrap.wrap(text, width)
        ax.text(0.5, y, "\n".join(lines), fontsize=size, color=INK_2, va="top", linespacing=1.35)
        y -= 0.2 * len(lines) + 0.15
    return y


def training_pipeline(runs, summaries):
    fig, ax = canvas("How the two detection models were trained",
                     "Same recipe for both species, run top to bottom; each species gets its own model.")
    cols = [(0.5, runs[0]), (4.1, runs[1])]
    w, h, gap, y0 = 3.4, 1.4, 0.3, 9.6
    for x, (sp, rows, args) in cols:
        n = split_counts(sp["data"])
        best = best_epoch(rows)
        minutes = rows[-1]["time"] / 60
        s = summaries.get(sp["name"], {})
        c = sp["color"]
        task = "oriented boxes (OBB)" if args.get("task") == "obb" else "upright boxes"
        test = [f"test mAP50 {100 * s['mAP50']:.1f} %", f"{s['test_photos']} unseen photos",
                f"count: {s['manual_total']} manual vs {s['model_total']} model"] if s else []
        steps = [
            (f"{sp['name']} photos", ["labelled microscope photos;", "duplicates of the same photo",
                                       "grouped so none leak across splits"]),
            ("Split by photo", [f"train {n['train']}  ·  valid {n['valid']}  ·  test {n['test']}"]),
            ("Fine-tune YOLOv8n", [f"start: {args.get('model')} (pretrained)", task,
                                   f"{args.get('epochs')} epochs, batch {args.get('batch')}, {args.get('imgsz')} px",
                                   f"Colab GPU, {minutes:.0f} min"]),
            ("Keep best epoch", [f"best.pt = epoch {int(best['epoch'])}",
                                 f"val mAP50 {100 * best['metrics/mAP50(B)']:.1f} %",
                                 f"val mAP50-95 {100 * best['metrics/mAP50-95(B)']:.1f} %"]),
            ("Test + export", test + ["→ best_int8.tflite"]),
        ]
        sizes = [1.25, 0.85, 1.5, 1.25, 1.5]
        y = y0
        for i, ((title, lines), bh) in enumerate(zip(steps, sizes)):
            box(ax, x, y - bh, w, bh, title, lines, color=c)
            if i < len(steps) - 1:
                arrow(ax, (x + w / 2, y - bh), (x + w / 2, y - bh - gap))
            y -= bh + gap
    notes(ax, ["Training photos teach the model, validation photos pick the best epoch, and test photos are "
               "only used once at the end for the final score.",
               "Int8 export stores the weights as 8-bit integers instead of 32-bit floats, so the model is "
               "smaller and fast enough for the Raspberry Pi 4 CPU.",
               "Green = Spirulina (the target culture); orange = Chlorella vulgaris (the contaminant)."],
          y - 0.05)
    save(fig, "training_pipeline")


def inference_pipeline():
    sys.path.insert(0, ROOT)
    from bioscan import config
    conf = cross = threshold = None
    try:
        import tomllib
        with open(os.path.join(ROOT, "bioscan.toml"), "rb") as fh:
            toml = tomllib.load(fh)
        conf = toml["model"]["confidence"]
        cross = toml["model"]["cross_model_iou"]
        threshold = toml["alerts"]["threshold_percent"]
    except (OSError, KeyError, ImportError):
        pass
    conf = conf if conf is not None else config.CONF_THRESHOLD
    cross = cross if cross is not None else 0.5
    threshold = threshold if threshold is not None else 100 * config.ALERT_THRESHOLD
    nms = config.NMS_IOU_THRESHOLD

    fig, ax = canvas("How a frame becomes a contamination reading",
                     "Runs on the Raspberry Pi 4 for every field of view the stage moves to.")
    cx = 4.0
    box(ax, cx - 1.8, 8.45, 3.6, 1.15, "Camera frame", ["USB webcam on the microscope,", "one field of view"], BLUE)
    box(ax, cx - 1.8, 6.95, 3.6, 1.15, "Preprocess", ["letterbox to the model's input size,", "scale to 8-bit"], BLUE)
    box(ax, 0.5, 5.05, 3.3, 1.45, "Spirulina model", ["YOLOv8n-OBB, int8", "rotated boxes for", "long filaments"], AQUA)
    box(ax, 4.2, 5.05, 3.3, 1.45, "Chlorella model", ["YOLOv8n, int8", "upright boxes for", "round cells"], ORANGE)
    box(ax, cx - 2.3, 3.0, 4.6, 1.6, "Filter + merge",
        [f"keep detections with confidence ≥ {conf:.2f}", f"NMS within each model (IoU {nms:.2f})",
         f"if the two models clash (IoU > {cross:.1f}),", "keep the more confident one"], PURPLE)
    box(ax, 0.5, 0.95, 3.7, 1.65, "Count + decide",
        ["contamination =", "Chlorella ÷ (all cells)", f"≥ {threshold:g} % → CRITICAL + email alert",
         f"margin ±{MARGIN:g} %"], CRITICAL)
    lo, hi = max(0.0, threshold - MARGIN), threshold + MARGIN
    ax.text(4.5, 2.25, f"Target margin of error ±{MARGIN:g} %:\nreadings between {lo:g} % and {hi:g} %\n"
            "are close to the threshold.\n(A set tolerance, not a measured spread.)", ha="left", va="top",
            fontsize=8.8, color=INK_2, linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))
    arrow(ax, (cx, 8.45), (cx, 8.1))
    arrow(ax, (cx - 0.6, 6.95), (2.15, 6.5), rad=0.15)
    arrow(ax, (cx + 0.6, 6.95), (5.85, 6.5), rad=-0.15)
    arrow(ax, (2.15, 5.05), (cx - 0.6, 4.6), "filaments", rad=0.15, dx=-0.15, ha="right")
    arrow(ax, (5.85, 5.05), (cx + 0.6, 4.6), "cells", rad=-0.15, dx=0.15)
    arrow(ax, (cx - 0.9, 3.0), (2.35, 2.6))
    notes(ax, ["Both models see the same frame. Running them separately lets each one specialise; the merge "
               "step stops one object being counted as both species. Counts from every field of view in a "
               "scan are added up before the ratio is taken."], 0.75, width=100, size=8.6)
    save(fig, "inference_pipeline")


def architecture():
    fig, ax = canvas("YOLOv8n network, as used in BioScan",
                     "One forward pass predicts every box at once. 'n' = nano, the smallest YOLOv8 size. "
                     "Data flows top to bottom.")
    x, w, gap = 0.5, 7.0, 0.42
    stages = [
        ("Input", ["RGB image, square and letterboxed; trained at 640 px"], BLUE, 0.85),
        ("Backbone", ["Conv + C2f blocks (CSP-style) pull out edges, textures and shapes",
                      "the image shrinks 8×, 16×, 32× while the features get richer",
                      "ends with SPPF (multi-scale pooling)"], BLUE, 1.35),
        ("Neck (PAN-FPN)", ["mixes the 3 scales top-down and bottom-up,",
                            "so small cells and long filaments are both seen in context"], PURPLE, 1.1),
        ("Head", ["anchor-free and decoupled: a box branch (+ angle for OBB)",
                  "and a class branch, predicting at all 3 scales"], ORANGE, 1.1),
        ("Output", ["boxes + class scores → NMS removes duplicates"], AQUA, 0.85),
    ]
    y = 9.6
    for i, (title, lines, color, h) in enumerate(stages):
        box(ax, x, y - h, w, h, title, lines, color=color)
        if i < len(stages) - 1:
            arrow(ax, (x + w / 2, y - h), (x + w / 2, y - h - gap))
        y -= h + gap
    notes(ax, ["Spirulina model uses the OBB head (box + angle) because filaments lie at any angle; the "
               "Chlorella model uses the standard detect head.",
               "Training starts from weights pretrained on everyday photos (COCO for detect, DOTA for OBB), then "
               "fine-tunes on microscope photos. This is transfer learning."], y - 0.1)
    save(fig, "yolov8n_architecture")


def main():
    runs = []
    for sp in SPECIES:
        rows, args = read_run(sp["run"])
        runs.append((sp, rows, args))
    with open(SUMMARY) as fh:
        summaries = {s["species"]: s for s in json.load(fh)}
    loss_curves(runs)
    metric_curves(runs)
    learning_rate(runs)
    test_results(runs, summaries)
    training_pipeline(runs, summaries)
    inference_pipeline()
    architecture()


if __name__ == "__main__":
    main()
