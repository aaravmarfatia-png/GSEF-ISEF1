"""Phase 3 analysis script: formulas, divide-by-zero guards and outputs."""

import csv
import math
import pathlib

import pytest

from analysis import analyze as an

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "analysis" / "sample_counts.csv"

HEADER = ("trial,concentration_pct,run,model_target,model_contaminant,manual1_target,manual1_contaminant,"
          "manual2_target,manual2_contaminant,tp,fp,fn,tn,consensus_time,alert_time,alert_triggered\n")


def test_precision_recall_f1_formulas():
    m = an.classification_metrics(tp=8, fp=2, fn=2, tn=88)
    assert m["precision"] == pytest.approx(0.8)
    assert m["recall"] == pytest.approx(0.8)
    assert m["f1"] == pytest.approx(0.8)
    assert m["accuracy"] == pytest.approx(0.96)


def test_metrics_never_divide_by_zero():
    m = an.classification_metrics(tp=0, fp=0, fn=0, tn=0)
    assert all(math.isnan(v) for v in m.values())
    m = an.classification_metrics(tp=0, fp=3, fn=0, tn=10)      # no Chlorella on the slide
    assert m["precision"] == 0 and math.isnan(m["recall"]) and math.isnan(m["f1"])
    assert an.contamination_pct(0, 0) == 0.0


def test_false_alarm_rate_and_latency(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text(HEADER
                    + "A,1,1,99,1,99,1,99,1,1,0,0,99,,,0\n"            # 1 %, no alert
                    + "B,1,2,97,3,99,1,99,1,1,2,0,97,100,100.5,1\n"     # manual 1 %, model alerted -> false alarm
                    + "C,3,1,97,3,97,3,97,3,3,0,0,97,200,200.25,1\n")   # 3 %, correct alert
    a = an.analyze(an.read_trials(path))
    assert (a["false_alarms"], a["below"]) == (1, 2)
    assert a["far"] == pytest.approx(50.0)
    assert a["latency"] == pytest.approx([0.5, 0.25])


def test_alert_worked_out_when_column_blank(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text(HEADER + "A,2,1,49,1,49,1,49,1,1,0,0,49,,,\n")
    (row,) = an.per_trial(an.read_trials(path))
    assert row["alert"] == 1                                       # exactly 2 % counts as an alert


def test_regression_and_tests_on_perfect_agreement():
    reg = an.regression([1, 2, 3, 4], [2, 4, 6, 8])
    assert reg["slope"] == pytest.approx(2) and reg["r2"] == pytest.approx(1)
    assert math.isnan(an.regression([5, 5, 5], [1, 2, 3])["r2"])   # no spread in x
    same = an.paired_tests([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert math.isnan(same["t_p"])                                 # identical data: nothing to test
    assert an.equivalence_test([0.0, 0.0, 0.0])["equivalent"]


def test_equivalence_test_rejects_a_clear_offset():
    assert not an.equivalence_test([0.5, 0.6, 0.55, 0.52, 0.58])["equivalent"]
    assert an.equivalence_test([0.01, -0.02, 0.0, 0.015, -0.01, 0.005])["equivalent"]


def test_bad_csv_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("trial,model_target\nA,5\n")
    with pytest.raises(ValueError, match="missing column"):
        an.read_trials(path)
    assert an.main([str(path), "--out", str(tmp_path / "out")]) == 2


def test_sample_csv_end_to_end(tmp_path, capsys):
    out = tmp_path / "out"
    assert an.main([str(SAMPLE), "--out", str(out)]) == 0
    for name in ("regression.png", "bland_altman.png", "accuracy_by_concentration.png",
                 "contamination_by_slide.png", "summary.csv", "per_trial.csv", "per_concentration.csv"):
        assert (out / name).stat().st_size > 0, name
    metrics = {row["metric"] for row in csv.DictReader(open(out / "summary.csv"))}
    assert {"precision", "recall", "F1", "false alarm rate below 2%", "paired t-test p (contamination %)"} <= metrics
    printed = capsys.readouterr().out
    assert "does NOT show that the model is as reliable" in printed or "significant difference" in printed
