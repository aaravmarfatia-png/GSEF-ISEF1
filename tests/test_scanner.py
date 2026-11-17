"""Full scan pass with every piece of hardware mocked."""

import csv

import numpy as np
import pytest

from bioscan.alerts import AlertManager
from bioscan.detector import Detection
from bioscan.scanner import LiveView, Scanner
from bioscan.stage import StageLink, serpentine_stops
from bioscan.state import SharedState
from fakes import FirmwareSerial, ScriptedDetector, StaticFrames, blank_frame

T = Detection(10, 10, 30, 30, 0, 0.9)   # Arthrospira platensis
C = Detection(50, 50, 70, 70, 1, 0.9)   # Chlorella vulgaris


class RecordingNotifier:
    def __init__(self):
        self.sent = []

    def send(self, subject, body, attachment_jpeg=None):
        self.sent.append(subject)
        return True


def build(per_stop, tmp_path, with_stage=True):
    ser = FirmwareSerial()
    stage = StageLink("/dev/fake", serial_factory=lambda *a: ser) if with_stage else None
    state = SharedState()
    notifier = RecordingNotifier()
    scanner = Scanner(StaticFrames(), ScriptedDetector(per_stop), state, AlertManager(notifier),
                      stage=stage, stops=serpentine_stops(), settle_s=0,
                      log_path=str(tmp_path / "scan_log.csv"), sleep=lambda s: None)
    return scanner, ser, state, notifier


def test_pass_visits_25_stops_and_returns_to_origin(tmp_path):
    scanner, ser, state, _ = build([[T] * 4], tmp_path)
    r = scanner.run_pass(1)
    moves = [s for s in ser.sent if s.startswith("MOVE")]
    assert len(moves) == 24 + 1                 # 24 moves between stops + 1 return
    assert scanner.frames.calls == 25
    assert r.return_error == (0, 0)
    assert ser.fw.x_pos == 0 and ser.fw.y_pos == 0
    assert state.snapshot()["stop_index"] == 25


def test_pass_below_limit_is_okay_and_no_email(tmp_path):
    # 25 stops x (4 target) + 1 contaminant on one stop => 1/101 = 0.99 %
    per_stop = [[T] * 4 + [C]] + [[T] * 4] * 24
    scanner, _, state, notifier = build(per_stop, tmp_path)
    r = scanner.run_pass(1)
    assert r.status == "okay" and r.alert is None and notifier.sent == []
    assert state.snapshot()["status"] == "okay"


def test_pass_at_limit_is_critical_and_emails_once(tmp_path):
    # 49 target + 1 contaminant = exactly 2 %
    per_stop = [[T, T, C]] + [[T, T]] * 23 + [[T]]
    scanner, _, state, notifier = build(per_stop, tmp_path)
    r = scanner.run_pass(1)
    assert (r.target, r.contaminant) == (49, 1)
    assert r.ratio == pytest.approx(0.02)
    assert r.status == "critical" and r.alert is not None and len(notifier.sent) == 1
    snap = state.snapshot()
    assert snap["status"] == "critical" and snap["last_alert"]["emailed"] is True


def test_empty_slide_reports_no_cells(tmp_path):
    scanner, _, _, notifier = build([[]], tmp_path)
    r = scanner.run_pass(1)
    assert r.status == "no cells" and r.ratio == 0.0 and notifier.sent == []


def test_scan_log_written(tmp_path):
    scanner, _, _, _ = build([[T, C]], tmp_path)
    scanner.run_pass(1)
    scanner.run_pass(2)
    rows = list(csv.DictReader(open(tmp_path / "scan_log.csv")))
    assert [r["pass"] for r in rows] == ["1", "2"]
    assert rows[0]["contamination_pct"] == "50.0000" and rows[0]["alert"] == "1"
    assert rows[1]["alert"] == "0"                     # cooldown
    assert rows[0]["return_error_x"] == "0"


def test_stage_returns_home_even_if_detector_crashes(tmp_path):
    class Boom:
        mode = "model"
        calls = 0

        def detect(self, frame):
            Boom.calls += 1
            if Boom.calls == 3:
                raise RuntimeError("model failure")
            return [T]

    scanner, ser, _, _ = build([[T]], tmp_path)
    scanner.detector = Boom()
    with pytest.raises(RuntimeError):
        scanner.run_pass(1)
    assert (ser.fw.x_pos, ser.fw.y_pos) == (0, 0)


def test_no_stage_mode(tmp_path):
    scanner, _, _, _ = build([[T]], tmp_path, with_stage=False)
    r = scanner.run_pass(1)
    assert r.return_error is None and scanner.frames.calls == 25


def test_live_view_throttles_and_encodes_jpeg():
    state = SharedState()
    t = [0.0]
    live = LiveView(state, fps=10, clock=lambda: t[0])
    live.detections = (T,)
    live.on_frame(blank_frame())
    first = state.get_jpeg()
    assert first[:2] == b"\xff\xd8"
    t[0] = 0.05                     # faster than 10 fps -> skipped
    live.on_frame(blank_frame(value=200))
    assert state.get_jpeg() is first
    t[0] = 0.2
    live.on_frame(blank_frame(value=200))
    assert state.get_jpeg() is not first
