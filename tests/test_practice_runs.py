"""The screen and motor practice runs, with everything simulated."""

import pytest

from bioscan import motor_test, screen_test
from bioscan.detector import StubDetector
from bioscan.simulate import SimulatedPicoSerial, load_firmware, make_sample_video
from bioscan.stage import StageLink, serpentine_stops


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    make_sample_video(path, seconds=1, fps=15, size=(160, 120))
    return path


def make_stage(fw=None):
    serial = SimulatedPicoSerial(fw)
    return StageLink("sim", serial_factory=lambda *a: serial), serial


def test_alert_fires_exactly_at_two_percent(video, tmp_path):
    notifier = screen_test.DryRunNotifier(log_path=str(tmp_path / "dry.log"))
    report = screen_test.check_alerts(video, notifier, results_dir=str(tmp_path))
    assert report["passed"]
    fired = [r["contamination_pct"] for r in report["rows"] if r["alert_fired"]]
    assert fired == pytest.approx([2.0, 2.0, 2.0, 3.0])
    assert len(notifier.sent) == 4


def test_fixed_count_detector_spreads_counts_over_stops():
    d = screen_test.FixedCountDetector(25)
    d.plan_pass(49, 1)
    per_stop = [d.detect(None) for _ in range(25)]
    assert sum(len(s) for s in per_stop) == 50
    assert sum(1 for s in per_stop for det in s if det.class_id == 1) == 1


def test_smoothness_check_measures_display_updates(video, tmp_path):
    report = screen_test.check_smoothness(video, StubDetector(), seconds=1.5, results_dir=str(tmp_path))
    assert report["updates"] > 5
    assert report["video_fps"] == pytest.approx(15)
    assert {"display_fps", "max_gap_ms", "passed"} <= set(report)


def test_motor_test_visits_25_stops_and_returns_exactly():
    stage, serial = make_stage()
    report = motor_test.run_motor_test(stage, serpentine_stops())
    assert report["passed"] and report["return_error"] == (0, 0)
    assert len(report["rows"]) == 25 and report["worst_stop_error"] == 0
    assert (serial.fw.x_pos, serial.fw.y_pos) == (0, 0)


def test_motor_test_refuses_a_grid_that_would_hit_the_edges():
    stage, serial = make_stage()
    report = motor_test.run_motor_test(stage, serpentine_stops(pitch=600))
    assert not report["passed"] and "outside the travel limits" in report["aborted"]
    assert not any(cmd.startswith("MOVE") for cmd in serial.sent)
    assert serial.fw.steps_taken == 0


def test_motor_test_refuses_to_start_away_from_origin():
    fw = load_firmware()
    fw.handle("MOVE 100 0")
    stage, serial = make_stage(fw)
    report = motor_test.run_motor_test(stage, serpentine_stops())
    assert "not (0, 0)" in report["aborted"]
    assert fw.x_pos == 100


def test_motor_test_reports_a_position_error():
    # A firmware that loses one step on every X move should show up as an error.
    fw = load_firmware()
    real_move = fw.move

    def lossy_move(dx, dy):
        return real_move(dx - (1 if dx > 0 else 0), dy)

    fw.move = lossy_move
    stage, _ = make_stage(fw)
    report = motor_test.run_motor_test(stage, serpentine_stops())
    assert not report["passed"]
    assert report["worst_stop_error"] > 0
