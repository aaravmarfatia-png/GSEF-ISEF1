import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_ml_figures import (GRID, HERE, INK, INK_2, MARGIN, MARGIN_NOTE, MUTED, PANEL, SPECIES, SUMMARY,
                             SURFACE, best_epoch, column, plt, read_run)
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
from matplotlib.patches import Rectangle

WIDTH, HEIGHT = 24, 20
TOP, BOTTOM = 11.5, 8.5
S = 1.9


def clean(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.8 * S)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(0.8 * S)
    ax.spines["bottom"].set_linewidth(0.8 * S)
    ax.tick_params(width=0.8 * S, length=3.5 * S)


def wrap(text, width_in, size):
    per_line = int(width_in * 72 / (size * 0.55))
    lines = []
    for part in text.split("\n"):
        lines.extend(textwrap.wrap(part, per_line))
    return lines


def header_height(lines, legend=False):
    return (0.32 + 0.19 * len(lines) + 0.12 + (0.3 if legend else 0)) * S


def draw_header(ax, title, lines, handles=None, labels=None):
    ax.axis("off")
    ax.text(0, 1, title, transform=ax.transAxes, va="top", ha="left", fontsize=16 * S, fontweight="bold",
            color=INK)
    ax.annotate("\n".join(lines), (0, 1), xycoords="axes fraction", xytext=(0, -26 * S),
                textcoords="offset points", va="top", ha="left", fontsize=9.5 * S, color=INK_2, linespacing=1.4)
    if handles:
        drop = (26 + 9.5 * 1.4 * len(lines) + 8) * S
        anchor = offset_copy(ax.transAxes, fig=ax.figure, y=-drop, units="points")
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 1), bbox_transform=anchor,
                  ncol=len(handles), frameon=False, fontsize=9 * S, borderaxespad=0, borderpad=0,
                  handlelength=2.4, columnspacing=2.2)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(5 * S, dy * S), textcoords="offset points", va="center",
                fontsize=8.5 * S, color=INK_2)


def loss_panel(sf, runs, w, h):
    losses = [("box_loss", "Box loss", "where the cell is"), ("cls_loss", "Class loss", "what it is"),
              ("dfl_loss", "DFL loss", "box-edge sharpness")]
    lines = wrap("Solid = training images, dashed = validation images the model does not learn from. "
                 "Both falling together means the model is learning, not memorising.", w - 0.6, 9.5 * S)
    hh = header_height(lines, legend=True)
    gs = sf.add_gridspec(4, len(runs), height_ratios=[hh] + [(h - hh) / 3] * 3)
    handles = [Line2D([], [], color=INK_2, linewidth=1.6 * S),
               Line2D([], [], color=INK_2, linewidth=1.6 * S, linestyle=(0, (5, 3)))]
    draw_header(sf.add_subplot(gs[0, :]), "Training loss per epoch", lines, handles,
                ["training images", "validation images"])
    for col, (sp, rows, args) in enumerate(runs):
        epochs = column(rows, "epoch")
        for row, (key, title, meaning) in enumerate(losses):
            ax = sf.add_subplot(gs[row + 1, col])
            train, val = column(rows, f"train/{key}"), column(rows, f"val/{key}")
            ax.plot(epochs, train, color=sp["color"], linewidth=1.6 * S, label="training")
            ax.plot(epochs, val, color=sp["color"], linewidth=1.6 * S, linestyle=(0, (5, 3)), label="validation")
            end_label(ax, epochs[-1], train[-1], f"train {train[-1]:.2f}", dy=-6 if train[-1] < val[-1] else 6)
            end_label(ax, epochs[-1], val[-1], f"val {val[-1]:.2f}", dy=6 if train[-1] < val[-1] else -6)
            ax.set_xlim(0, epochs[-1] * 1.32)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_ylim(bottom=0)
            ax.set_title(f"{sp['name']}\n{title} ({meaning})", loc="left", fontsize=10 * S, color=INK,
                         fontweight="bold")
            ax.set_xlabel("Epoch")
            if col == 0:
                ax.set_ylabel("Loss (lower is better)")
            clean(ax)


def metric_panel(sf, runs, w, h):
    metrics = [("metrics/precision(B)", "Precision", "of the cells it found, how many were real"),
               ("metrics/recall(B)", "Recall", "of the real cells, how many it found"),
               ("metrics/mAP50(B)", "mAP50", "overall accuracy, box overlap ≥ 50 %"),
               ("metrics/mAP50-95(B)", "mAP50-95", "strict box overlap 50–95 %")]
    lines = wrap("Scored on the validation photos after every epoch. Dot = the epoch whose weights were kept "
                 f"(best.pt). Shaded = {MARGIN_NOTE}.", w - 0.6, 9.5 * S)
    hh = header_height(lines, legend=True)
    gs = sf.add_gridspec(5, 1, height_ratios=[hh] + [(h - hh) / 4] * 4)
    handles = [Line2D([], [], color=sp["color"], linewidth=1.6 * S) for sp, _, _ in runs]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=MUTED, alpha=0.3, edgecolor="none"))
    draw_header(sf.add_subplot(gs[0]), "Validation accuracy per epoch", lines, handles,
                [sp["name"] for sp, _, _ in runs] + [f"±{MARGIN:g} % target margin"])
    axes = [sf.add_subplot(gs[i + 1]) for i in range(4)]
    for ax, (key, title, meaning) in zip(axes, metrics):
        ends = [100 * rows[-1][key] for _, rows, _ in runs]
        close = len(ends) == 2 and abs(ends[0] - ends[1]) < 16
        for sp, rows, args in runs:
            epochs, values = column(rows, "epoch"), [100 * v for v in column(rows, key)]
            ax.fill_between(epochs, [v - MARGIN for v in values], [v + MARGIN for v in values],
                            color=sp["color"], alpha=0.18, linewidth=0)
            ax.plot(epochs, values, color=sp["color"], linewidth=1.6 * S, label=sp["name"])
            best = best_epoch(rows)
            ax.scatter([best["epoch"]], [100 * best[key]], s=40 * S * S, color=sp["color"], edgecolor=SURFACE,
                       linewidth=1.2 * S, zorder=4)
            dy = (2 if values[-1] == max(ends) else -7) if close else 0
            end_label(ax, epochs[-1], values[-1], f"{sp['name'].split()[0]} {values[-1]:.1f} %", dy=dy)
        ax.set_xlim(0, 122)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_title(f"{title}  ·  {meaning}", loc="left", color=INK, fontweight="bold", fontsize=10.5 * S)
        ax.set_ylabel("Percent")
        clean(ax)
    axes[-1].set_xlabel("Epoch")


def test_panel(sf, runs, summaries, w, h):
    keys = [("precision", "Precision"), ("recall", "Recall"), ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95")]
    present = [(sp, summaries[sp["name"]]) for sp, _, _ in runs if sp["name"] in summaries]
    lines = wrap(f"best.pt scored once (confidence ≥ {present[0][1]['conf']:.2f}) on test photos never used in "
                 f"training or model selection. Whiskers = {MARGIN_NOTE}.", w - 0.6, 9.5 * S)
    hh = header_height(lines)
    gs = sf.add_gridspec(2, 2, height_ratios=[hh, h - hh], width_ratios=[1.55, 1])
    draw_header(sf.add_subplot(gs[0, :]), "Final accuracy on held-out test photos", lines)
    ax = sf.add_subplot(gs[1, 0])
    width, gap = 0.36, 0.04
    for i, (sp, s) in enumerate(present):
        offset = (i - (len(present) - 1) / 2) * (width + gap)
        xs = [k + offset for k in range(len(keys))]
        vals = [100 * s[k] for k, _ in keys]
        ax.bar(xs, vals, width=width, color=sp["color"], label=f"{sp['name']} ({s['test_photos']} test photos)",
               edgecolor=SURFACE, linewidth=2 * S)
        ax.errorbar(xs, vals, yerr=MARGIN, fmt="none", ecolor=INK_2, elinewidth=1.3 * S, capsize=4 * S,
                    capthick=1.3 * S, zorder=3, label=f"±{MARGIN:g} % target margin" if i == 0 else None)
        for x, v in zip(xs, vals):
            ax.text(x, v + MARGIN + 1.2, f"{v:.1f} ± {MARGIN:g}", ha="center", va="bottom", fontsize=9 * S,
                    color=INK)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([label for _, label in keys], fontsize=10 * S, color=INK_2)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percent")
    ax.legend(frameon=False, loc="upper center", fontsize=9 * S, ncol=3)
    clean(ax)

    table_ax = sf.add_subplot(gs[1, 1])
    table_ax.axis("off")
    table_ax.set_title("Counts on the same test photos", loc="left", fontweight="bold", color=INK,
                       fontsize=10.5 * S)
    header_row = ["", "Test\nphotos", "Manual\ncount", "Model\ncount", "Colab GPU\ntime / photo"]
    body = [[sp["name"].replace(" ", "\n"), f"{s['test_photos']}", f"{s['manual_total']}", f"{s['model_total']}",
             f"{s['colab_gpu_ms_per_photo_median']:.0f} ms\n(median)"] for sp, s in present]
    table = table_ax.table(cellText=body, colLabels=header_row, loc="upper center", cellLoc="center",
                           colWidths=[0.24, 0.17, 0.18, 0.17, 0.24], bbox=[0, 0.45, 1, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(9 * S)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.8 * S)
        cell.set_facecolor(PANEL if r == 0 else SURFACE)
        cell.get_text().set_color(INK if r == 0 or c == 0 else INK_2)
        if r == 0:
            cell.get_text().set_fontweight("bold")
    diffs = [f"{sp['name']}: model counted {s['model_total'] - s['manual_total']:+d} "
             f"({100 * (s['model_total'] - s['manual_total']) / s['manual_total']:+.1f} %) vs manual"
             for sp, s in present]
    table_ax.text(0, 0.36, "\n".join(diffs), transform=table_ax.transAxes, va="top", ha="left",
                  fontsize=9 * S, color=INK_2, linespacing=1.6)


def main():
    runs = [(sp, *read_run(sp["run"])) for sp in SPECIES]
    with open(SUMMARY) as fh:
        summaries = {s["species"]: s for s in json.load(fh)}
    rc = {"font.size": 10 * S, "axes.titlesize": 11 * S, "axes.labelsize": 10 * S,
          "xtick.labelsize": 9 * S, "ytick.labelsize": 9 * S}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(WIDTH, HEIGHT), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.25, h_pad=0.25, wspace=0.04, hspace=0.04)
        top, bottom = fig.subfigures(2, 1, height_ratios=[TOP, BOTTOM], hspace=0.03)
        left, right = top.subfigures(1, 2, wspace=0.03)
        loss_panel(left, runs, WIDTH / 2, TOP)
        metric_panel(right, runs, WIDTH / 2, TOP)
        test_panel(bottom, runs, summaries, WIDTH, BOTTOM)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(HERE, f"ml_results_{WIDTH}x{HEIGHT}.{ext}"), dpi=200)
        plt.close(fig)
    print(f"Wrote ml_results_{WIDTH}x{HEIGHT}.png and .pdf")


if __name__ == "__main__":
    main()
