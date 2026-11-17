"""Compare the model's counts with two independent manual counts.

    python -m analysis.analyze analysis/sample_counts.csv --out analysis_output

Input: one row per slide (trial), with these columns:

    trial, concentration_pct, run,
    model_target, model_contaminant,
    manual1_target, manual1_contaminant,
    manual2_target, manual2_contaminant,
    tp, fp, fn, tn,
    consensus_time, alert_time, alert_triggered

target = Arthrospira platensis, contaminant = Chlorella vulgaris.
tp = contaminant cells the model labelled correctly, fp = target cells it
labelled as contaminant, fn = contaminant cells it missed, tn = target cells it
labelled correctly (from checking each model box against the manual count).
consensus_time / alert_time are in seconds (e.g. from results/scan_log.csv);
leave them blank when no alert was raised. alert_triggered is 1/0; if blank it
is worked out from the model's contamination. Lines starting with # are ignored.

Writes PNG charts plus summary.csv, per_trial.csv and per_concentration.csv.
"""

import argparse
import csv
import math
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

THRESHOLD_PCT = 2.0
AGREEMENT_MARGIN_PCT = 0.1     # target: model within ±0.1 percentage points of the manual counts
ACCURACY_TARGET = 0.90
ALPHA = 0.05

REQUIRED = [
    "trial", "concentration_pct", "model_target", "model_contaminant",
    "manual1_target", "manual1_contaminant", "manual2_target", "manual2_contaminant",
    "tp", "fp", "fn", "tn",
]
OPTIONAL = ["run", "consensus_time", "alert_time", "alert_triggered"]
INT_COLUMNS = REQUIRED[2:] + ["run", "alert_triggered"]

# Chart colours (validated for colour-blind separation); shapes are a second cue.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
NAN = float("nan")


def read_trials(path):
    with open(path, newline="") as fh:
        lines = [line for line in fh if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(missing)}")
    trials = []
    for line_no, row in enumerate(reader, start=2):
        trial = {}
        for col in REQUIRED + OPTIONAL:
            raw = (row.get(col) or "").strip()
            if col == "trial":
                trial[col] = raw
            elif raw == "":
                if col in REQUIRED:
                    raise ValueError(f"row {line_no}: {col} is empty")
                trial[col] = None
            else:
                try:
                    trial[col] = int(raw) if col in INT_COLUMNS else float(raw)
                except ValueError:
                    raise ValueError(f"row {line_no}: {col} should be a number, got {raw!r}") from None
                if col in INT_COLUMNS and trial[col] < 0:
                    raise ValueError(f"row {line_no}: {col} can't be negative")
        trials.append(trial)
    if not trials:
        raise ValueError(f"{path} has no data rows")
    return trials


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else NAN


def contamination_pct(target, contaminant):
    total = target + contaminant
    return 100.0 * contaminant / total if total else 0.0


def classification_metrics(tp, fp, fn, tn):
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    if math.isnan(precision) or math.isnan(recall) or precision + recall == 0:
        f1 = NAN
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "accuracy": safe_div(tp + tn, tp + tn + fp + fn)}


def per_trial(trials, threshold_pct=THRESHOLD_PCT):
    rows = []
    for t in trials:
        model = contamination_pct(t["model_target"], t["model_contaminant"])
        m1 = contamination_pct(t["manual1_target"], t["manual1_contaminant"])
        m2 = contamination_pct(t["manual2_target"], t["manual2_contaminant"])
        manual = (m1 + m2) / 2
        alert = t["alert_triggered"]
        if alert is None:
            alert = int(model >= threshold_pct)
        latency = None
        if alert and t["consensus_time"] is not None and t["alert_time"] is not None:
            latency = t["alert_time"] - t["consensus_time"]
        rows.append({
            "trial": t["trial"], "concentration_pct": t["concentration_pct"], "run": t["run"],
            "model_pct": model, "manual1_pct": m1, "manual2_pct": m2, "manual_mean_pct": manual,
            "diff_vs_manual1": model - m1, "diff_vs_manual2": model - m2, "diff_vs_mean": model - manual,
            "alert": alert, "latency_s": latency,
            **classification_metrics(t["tp"], t["fp"], t["fn"], t["tn"]),
        })
    return rows


def by_concentration(trials):
    groups = {}
    for t in trials:
        groups.setdefault(t["concentration_pct"], []).append(t)
    out = []
    for conc in sorted(groups):
        g = groups[conc]
        sums = {k: sum(t[k] for t in g) for k in ("tp", "fp", "fn", "tn")}
        out.append({"concentration_pct": conc, "slides": len(g), **sums, **classification_metrics(**sums)})
    return out


def false_alarm_rate(rows, threshold_pct=THRESHOLD_PCT):
    """Share of runs below the limit (by the manual counts) where the model still alerted, in %."""
    below = [r for r in rows if r["manual_mean_pct"] < threshold_pct]
    false_alarms = sum(1 for r in below if r["alert"])
    return safe_div(100.0 * false_alarms, len(below)), false_alarms, len(below)


def missed_alert_rate(rows, threshold_pct=THRESHOLD_PCT):
    at_or_above = [r for r in rows if r["manual_mean_pct"] >= threshold_pct]
    missed = sum(1 for r in at_or_above if not r["alert"])
    return safe_div(100.0 * missed, len(at_or_above)), missed, len(at_or_above)


def regression(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return {"n": len(x), "slope": NAN, "intercept": NAN, "r2": NAN, "p": NAN}
    fit = stats.linregress(x, y)
    return {"n": len(x), "slope": fit.slope, "intercept": fit.intercept,
            "r2": fit.rvalue ** 2, "p": fit.pvalue}


def paired_tests(model, manual):
    """Paired t-test and Wilcoxon signed-rank test on the same slides."""
    diffs = np.asarray(model, float) - np.asarray(manual, float)
    result = {"n": len(diffs), "mean_diff": float(np.mean(diffs)), "t_p": NAN, "wilcoxon_p": NAN}
    if len(diffs) < 3 or np.all(diffs == diffs[0]):
        return result     # not enough data, or no variation to test
    result["t_p"] = float(stats.ttest_rel(model, manual).pvalue)
    if np.any(diffs != 0):
        result["wilcoxon_p"] = float(stats.wilcoxon(diffs).pvalue)
    return result


def equivalence_test(diffs, margin=AGREEMENT_MARGIN_PCT, alpha=ALPHA):
    """Two one-sided t-tests (TOST): is the mean difference inside ±margin?"""
    diffs = np.asarray(diffs, float)
    n = len(diffs)
    if n < 3:
        return {"p": NAN, "equivalent": False}
    se = np.std(diffs, ddof=1) / math.sqrt(n)
    if se == 0:
        inside = abs(np.mean(diffs)) < margin
        return {"p": 0.0 if inside else 1.0, "equivalent": bool(inside)}
    mean = np.mean(diffs)
    p_lower = 1 - stats.t.cdf((mean + margin) / se, n - 1)   # H0: mean <= -margin
    p_upper = stats.t.cdf((mean - margin) / se, n - 1)       # H0: mean >= +margin
    p = float(max(p_lower, p_upper))
    return {"p": p, "equivalent": p < alpha}


def bland_altman(model, manual):
    model, manual = np.asarray(model, float), np.asarray(manual, float)
    diffs = model - manual
    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else NAN
    return {"bias": bias, "sd": sd, "lower": bias - 1.96 * sd, "upper": bias + 1.96 * sd,
            "means": (model + manual) / 2, "diffs": diffs}


def fmt(value, digits=3, pct=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value * 100:.1f}%" if pct else f"{value:.{digits}f}"


def analyze(trials):
    rows = per_trial(trials)
    totals = {k: sum(t[k] for t in trials) for k in ("tp", "fp", "fn", "tn")}
    overall = classification_metrics(**totals)
    groups = by_concentration(trials)

    diffs_mean = [r["diff_vs_mean"] for r in rows]
    within = [abs(d) <= AGREEMENT_MARGIN_PCT for d in diffs_mean]
    latencies = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    far, false_alarms, below = false_alarm_rate(rows)
    mar, missed, at_or_above = missed_alert_rate(rows)

    model_c = [t["model_contaminant"] for t in trials]
    manual_c = [(t["manual1_contaminant"] + t["manual2_contaminant"]) / 2 for t in trials]
    model_t = [t["model_target"] for t in trials]
    manual_t = [(t["manual1_target"] + t["manual2_target"]) / 2 for t in trials]

    model_pct = [r["model_pct"] for r in rows]
    manual_pct = [r["manual_mean_pct"] for r in rows]

    return {
        "rows": rows, "groups": groups, "overall": overall, "totals": totals,
        "mean_abs_diff": statistics.mean(abs(d) for d in diffs_mean),
        "mean_abs_diff_1": statistics.mean(abs(r["diff_vs_manual1"]) for r in rows),
        "mean_abs_diff_2": statistics.mean(abs(r["diff_vs_manual2"]) for r in rows),
        "share_within": sum(within) / len(within),
        "latency": latencies,
        "far": far, "false_alarms": false_alarms, "below": below,
        "mar": mar, "missed": missed, "at_or_above": at_or_above,
        "reg_contaminant": regression(manual_c, model_c),
        "reg_target": regression(manual_t, model_t),
        "reg_counters": regression([t["manual1_contaminant"] for t in trials],
                                   [t["manual2_contaminant"] for t in trials]),
        "paired_pct": paired_tests(model_pct, manual_pct),
        "paired_counts": paired_tests(model_c, manual_c),
        "tost": equivalence_test(diffs_mean),
        "bland_altman": bland_altman(model_pct, manual_pct),
        "model_c": model_c, "manual_c": manual_c, "model_t": model_t, "manual_t": manual_t,
    }


def summary_rows(a):
    def met(ok):
        return "" if ok is None else ("yes" if ok else "no")

    lat = a["latency"]
    acc_groups_ok = all(not math.isnan(g["accuracy"]) and g["accuracy"] > ACCURACY_TARGET for g in a["groups"])
    p = a["paired_pct"]
    return [
        ("slides", len(a["rows"]), "", "", ""),
        ("mean |model - manual mean| (percentage points)", fmt(a["mean_abs_diff"], 3), "<= 0.1",
         met(a["mean_abs_diff"] <= AGREEMENT_MARGIN_PCT), ""),
        ("mean |model - counter 1| (percentage points)", fmt(a["mean_abs_diff_1"], 3), "<= 0.1",
         met(a["mean_abs_diff_1"] <= AGREEMENT_MARGIN_PCT), ""),
        ("mean |model - counter 2| (percentage points)", fmt(a["mean_abs_diff_2"], 3), "<= 0.1",
         met(a["mean_abs_diff_2"] <= AGREEMENT_MARGIN_PCT), ""),
        ("slides within ±0.1 points of manual mean", fmt(a["share_within"], pct=True), "", "", ""),
        ("accuracy (all slides)", fmt(a["overall"]["accuracy"], pct=True), "> 90%",
         met(a["overall"]["accuracy"] > ACCURACY_TARGET),
         "most cells are Arthrospira, so this stays high even if Chlorella detection is weak; "
         "check precision and recall too"),
        ("accuracy > 90% at every concentration", "", "", met(acc_groups_ok), ""),
        ("precision", fmt(a["overall"]["precision"]), "", "", "TP / (TP + FP)"),
        ("recall", fmt(a["overall"]["recall"]), "", "", "TP / (TP + FN)"),
        ("F1", fmt(a["overall"]["f1"]), "", "", ""),
        ("alert latency mean (s)", fmt(statistics.mean(lat) if lat else NAN, 3), "", "", f"{len(lat)} alerts"),
        ("alert latency max (s)", fmt(max(lat) if lat else NAN, 3), "", "", ""),
        ("false alarm rate below 2%", fmt(a["far"] / 100 if not math.isnan(a["far"]) else NAN, pct=True),
         "", "", f"{a['false_alarms']} of {a['below']} runs below 2%"),
        ("missed alert rate at/above 2%", fmt(a["mar"] / 100 if not math.isnan(a["mar"]) else NAN, pct=True),
         "", "", f"{a['missed']} of {a['at_or_above']} runs at/above 2%"),
        ("regression r² (Chlorella counts, model vs manual)", fmt(a["reg_contaminant"]["r2"]), "", "",
         f"slope {fmt(a['reg_contaminant']['slope'])}, intercept {fmt(a['reg_contaminant']['intercept'])}"),
        ("regression r² (Arthrospira counts, model vs manual)", fmt(a["reg_target"]["r2"]), "", "",
         f"slope {fmt(a['reg_target']['slope'])}, intercept {fmt(a['reg_target']['intercept'])}"),
        ("regression r² (counter 1 vs counter 2, Chlorella)", fmt(a["reg_counters"]["r2"]), "", "",
         "how well the two people agree with each other"),
        ("paired t-test p (contamination %)", fmt(p["t_p"], 4), "", "", f"alpha {ALPHA}"),
        ("Wilcoxon signed-rank p (contamination %)", fmt(p["wilcoxon_p"], 4), "", "", f"alpha {ALPHA}"),
        ("paired t-test p (Chlorella counts)", fmt(a["paired_counts"]["t_p"], 4), "", "", f"alpha {ALPHA}"),
        ("equivalence test (TOST, ±0.1 points) p", fmt(a["tost"]["p"], 4), "< 0.05",
         met(a["tost"]["equivalent"]), "p < 0.05 means the difference is shown to be within ±0.1"),
        ("Bland-Altman bias (percentage points)", fmt(a["bland_altman"]["bias"], 3), "", "", ""),
        ("Bland-Altman 95% limits of agreement", f"{fmt(a['bland_altman']['lower'], 3)} to "
         f"{fmt(a['bland_altman']['upper'], 3)}", "inside ±0.1",
         met(a["bland_altman"]["lower"] >= -AGREEMENT_MARGIN_PCT and a["bland_altman"]["upper"] <= AGREEMENT_MARGIN_PCT)
         if not math.isnan(a["bland_altman"]["sd"]) else None, ""),
    ]


def interpretation(a):
    p = a["paired_pct"]["t_p"]
    lines = []
    if math.isnan(p):
        lines.append("Not enough varied data for a paired test.")
    elif p < ALPHA:
        lines.append(
            f"The paired t-test found a statistically significant difference between the model's and the "
            f"manual contamination values (p = {p:.4f} < {ALPHA}). The mean difference is "
            f"{a['paired_pct']['mean_diff']:+.3f} percentage points.")
    else:
        lines.append(
            f"The paired t-test did not detect a significant difference between the model's and the manual "
            f"contamination values (p = {p:.4f} >= {ALPHA}). This does NOT show that the model is as reliable "
            "as a human counter: a non-significant result can also come from a small sample or noisy data.")
    if a["tost"]["equivalent"]:
        lines.append(
            f"The equivalence test (TOST) supports agreement within ±{AGREEMENT_MARGIN_PCT} percentage points "
            f"(p = {a['tost']['p']:.4f}).")
    else:
        lines.append(
            f"The equivalence test (TOST) could not show agreement within ±{AGREEMENT_MARGIN_PCT} percentage "
            f"points (p = {fmt(a['tost']['p'], 4)}).")
    lines.append(
        "To claim agreement, rely on the equivalence test and the Bland-Altman limits of agreement (both "
        "against the ±0.1 point target), compare the model-vs-human difference with the human-vs-human "
        "difference, and consider an intraclass correlation (ICC). Use more slides per concentration to "
        "tighten the estimates.")
    return lines


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _legend_above(ax, ncols):
    # A row between the title and the plot, so it never covers the data.
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncols=ncols, labelcolor=INK_2, borderaxespad=0.3)


def _style(ax, title, xlabel, ylabel, title_pad=10):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=title_pad)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED)


def _figure(ncols=1, width=6.5):
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, 4.6), facecolor=SURFACE)
    return fig, axes


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def chart_regression(a, out_dir):
    fig, axes = _figure(2, 5.2)
    panels = [("Chlorella vulgaris", a["manual_c"], a["model_c"], a["reg_contaminant"]),
              ("Arthrospira platensis", a["manual_t"], a["model_t"], a["reg_target"])]
    for ax, (name, x, y, reg) in zip(axes, panels):
        _style(ax, f"{name} counts", "Manual count (mean of 2 counters)", "Model count")
        smallest, largest = min(min(x), min(y)), max(max(x), max(y))
        # Start at 0 unless every value is far from it, so the points aren't squeezed into a corner.
        lo = 0 if smallest < 0.5 * largest else smallest * 0.95
        hi = largest * 1.05 or 1
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.2, linestyle="--", label="Perfect agreement (y = x)")
        ax.scatter(x, y, s=42, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3, label="Slide")
        if not math.isnan(reg["slope"]):
            xs = np.array([lo, hi])
            ax.plot(xs, reg["intercept"] + reg["slope"] * xs, color=ORANGE, linewidth=2,
                    label=f"Fit: y = {reg['slope']:.2f}x {'-' if reg['intercept'] < 0 else '+'} "
                          f"{abs(reg['intercept']):.1f}, r² = {reg['r2']:.3f}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK_2)
    return _save(fig, out_dir, "regression.png")


def chart_bland_altman(a, out_dir):
    ba = a["bland_altman"]
    fig, ax = _figure()
    _style(ax, "Model vs manual contamination (Bland-Altman)",
           "Mean of model and manual contamination (%)", "Model − manual (percentage points)", title_pad=46)
    ax.axhspan(-AGREEMENT_MARGIN_PCT, AGREEMENT_MARGIN_PCT, color=AQUA, alpha=0.12, linewidth=0,
               label=f"Target ±{AGREEMENT_MARGIN_PCT} points")
    ax.scatter(ba["means"], ba["diffs"], s=42, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3, label="Slide")
    ax.axhline(ba["bias"], color=ORANGE, linewidth=2, label=f"Mean difference {ba['bias']:+.3f}")
    if not math.isnan(ba["sd"]):
        for value in (ba["lower"], ba["upper"]):
            ax.axhline(value, color=ORANGE, linewidth=1.2, linestyle="--")
        ax.plot([], [], color=ORANGE, linewidth=1.2, linestyle="--",
                label=f"95% limits {ba['lower']:+.3f} to {ba['upper']:+.3f}")
    _legend_above(ax, 2)
    return _save(fig, out_dir, "bland_altman.png")


def chart_accuracy(a, out_dir):
    groups = a["groups"]
    labels = [f"{g['concentration_pct']:g}%" for g in groups]
    x = np.arange(len(groups))
    fig, axes = _figure(2, 5.2)

    ax = axes[0]
    _style(ax, "Accuracy by Chlorella concentration", "Prepared concentration", "Accuracy (%)", title_pad=26)
    acc = [0 if math.isnan(g["accuracy"]) else g["accuracy"] * 100 for g in groups]
    ax.bar(x, acc, width=0.6, color=BLUE, edgecolor=SURFACE, linewidth=2, label="Accuracy")
    ax.axhline(ACCURACY_TARGET * 100, color=ORANGE, linewidth=2, linestyle="--", label="90% target")
    for xi, v in zip(x, acc):
        ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(x, labels)
    ax.set_ylim(min(80, min(acc) - 5), 101)
    _legend_above(ax, 2)

    ax = axes[1]
    _style(ax, "Precision, recall and F1 for Chlorella", "Prepared concentration", "Score", title_pad=26)
    width = 0.26
    for offset, key, color, label in ((-width, "precision", BLUE, "Precision"),
                                      (0, "recall", ORANGE, "Recall"),
                                      (width, "f1", AQUA, "F1")):
        values = [g[key] for g in groups]
        heights = [0 if math.isnan(v) else v for v in values]
        ax.bar(x + offset, heights, width=width, color=color, edgecolor=SURFACE, linewidth=2, label=label)
        for xi, v in zip(x + offset, values):
            if math.isnan(v):
                ax.text(xi, 0.02, "n/a", ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    _legend_above(ax, 3)
    return _save(fig, out_dir, "accuracy_by_concentration.png")


def chart_contamination(a, out_dir):
    rows = sorted(a["rows"], key=lambda r: (r["concentration_pct"], r["run"] or 0))
    x = np.arange(len(rows))
    fig, ax = _figure(width=9)
    _style(ax, "Contamination per slide", "Slide (sorted by prepared concentration)", "Contamination (%)")
    ax.axhline(THRESHOLD_PCT, color=MUTED, linewidth=1.2, linestyle="--", label="2% alert limit")
    series = (("model_pct", BLUE, "o", "Model"),
              ("manual1_pct", ORANGE, "s", "Counter 1"),
              ("manual2_pct", AQUA, "^", "Counter 2"))
    for key, color, marker, label in series:
        ax.scatter(x, [r[key] for r in rows], s=46, color=color, marker=marker,
                   edgecolor=SURFACE, linewidth=1.2, zorder=3, label=label)
    alerts = [i for i, r in enumerate(rows) if r["alert"]]
    if alerts:
        ax.scatter(x[alerts], [rows[i]["model_pct"] for i in alerts], s=150, facecolor="none",
                   edgecolor=INK, linewidth=1.2, zorder=4, label="Alert raised")
    ax.set_xticks(x, [r["trial"] for r in rows], rotation=90, fontsize=7)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK_2)
    return _save(fig, out_dir, "contamination_by_slide.png")


def write_outputs(a, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "summary.csv"), ["metric", "value", "target", "met", "note"], summary_rows(a))
    trial_cols = ["trial", "concentration_pct", "run", "model_pct", "manual1_pct", "manual2_pct",
                  "manual_mean_pct", "diff_vs_manual1", "diff_vs_manual2", "diff_vs_mean",
                  "accuracy", "precision", "recall", "f1", "alert", "latency_s"]
    write_csv(os.path.join(out_dir, "per_trial.csv"), trial_cols,
              [[_cell(r[c]) for c in trial_cols] for r in a["rows"]])
    group_cols = ["concentration_pct", "slides", "tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "f1"]
    write_csv(os.path.join(out_dir, "per_concentration.csv"), group_cols,
              [[_cell(g[c]) for c in group_cols] for g in a["groups"]])
    return [chart_regression(a, out_dir), chart_bland_altman(a, out_dir),
            chart_accuracy(a, out_dir), chart_contamination(a, out_dir)]


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:.4f}"
    return value


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.analyze",
                                description="Compare model counts with manual counts.")
    p.add_argument("csv", help="input CSV (see analysis/sample_counts.csv)")
    p.add_argument("--out", default="analysis_output", help="folder for charts and CSVs")
    args = p.parse_args(argv)

    try:
        trials = read_trials(args.csv)
    except (OSError, ValueError) as exc:
        print(f"Can't read the data: {exc}")
        return 2

    a = analyze(trials)
    charts = write_outputs(a, args.out)

    width = max(len(r[0]) for r in summary_rows(a))
    print(f"Analysed {len(trials)} slides from {args.csv}\n")
    for metric, value, target, met, note in summary_rows(a):
        extra = "  ".join(s for s in (f"target {target}" if target else "", f"met: {met}" if met else "", note) if s)
        print(f"  {metric:<{width}}  {str(value):>18}  {extra}")
    print("\nAccuracy by concentration")
    for g in a["groups"]:
        print(f"  {g['concentration_pct']:>5g}%  {g['slides']} slides  accuracy {fmt(g['accuracy'], pct=True)}  "
              f"precision {fmt(g['precision'])}  recall {fmt(g['recall'])}  F1 {fmt(g['f1'])}")
    print("\nInterpretation")
    for line in interpretation(a):
        print(f"  - {line}")
    print(f"\nSaved {', '.join(os.path.basename(c) for c in charts)}, summary.csv, per_trial.csv "
          f"and per_concentration.csv to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
