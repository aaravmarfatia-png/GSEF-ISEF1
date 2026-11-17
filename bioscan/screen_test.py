"""Practice run for the display and alerts, using a video instead of the webcam.

    python -m bioscan.screen_test                      # sample video, stub detections
    python -m bioscan.screen_test --model models/model.tflite --video my_clip.mp4

1. Smoothness: plays the video through the same frame grabber and display code
   a real scan uses, with a scan running at the same time, and measures how
   often the display image updates.
2. Alert timing: runs passes with counts set just below, exactly at and above
   2 %, and checks that an alert fires on exactly the passes at or above the
   limit. Alerts go to the dry-run log unless --send-email is given.

The stage is simulated, so no hardware is needed.
"""

import argparse
import logging
import os
import statistics
import sys
import threading
import time

from . import config
from .alerts import AlertManager, DryRunNotifier, EmailNotifier, EmailSettings
from .camera import FrameGrabber, VideoFileSource
from .counting import is_critical
from .detector import Detection, StubDetector, TFLiteDetector
from .scanner import LiveView, Scanner
from .simulate import SimulatedPicoSerial
from .stage import StageLink
from .state import SharedState

log = logging.getLogger("bioscan.screen_test")

DEFAULT_VIDEO = os.path.join("samples", "sample_field.mp4")

# (Arthrospira, Chlorella) for each pass of the alert check.
ALERT_CASES = [
    (99, 1),     # 1.00 %
    (50, 1),     # 1.96 %
    (99, 2),     # 1.98 %
    (49, 1),     # 2.00 %
    (98, 2),     # 2.00 %
    (147, 3),    # 2.00 %
    (97, 3),     # 3.00 %
    (0, 0),      # empty slide
]


class FixedCountDetector:
    """Ignores the image and reports a set number of cells, spread over the grid stops."""

    mode = "scripted"

    def __init__(self, stops):
        self.stops = stops
        self._queue = []

    def plan_pass(self, target, contaminant):
        self._queue = []
        for i in range(self.stops):
            t = target // self.stops + (1 if i < target % self.stops else 0)
            c = contaminant // self.stops + (1 if i < contaminant % self.stops else 0)
            box = Detection(0, 0, 10, 10, config.TARGET_CLASS_ID, 0.9)
            bad = Detection(20, 20, 30, 30, config.CONTAMINANT_CLASS_ID, 0.9)
            self._queue.append([box] * t + [bad] * c)

    def detect(self, frame):
        return self._queue.pop(0)


def _simulated_stage():
    return StageLink("simulated", serial_factory=lambda *a: SimulatedPicoSerial())


def check_smoothness(video, detector, seconds=10.0, results_dir=config.RESULTS_DIR, return_gaps=False):
    """Run scans on the video for `seconds` and measure display updates."""
    state = SharedState(model_mode=getattr(detector, "mode", "model"))
    update_times = []
    set_jpeg = state.set_jpeg

    def timed_set_jpeg(jpeg):
        update_times.append(time.monotonic())
        set_jpeg(jpeg)

    state.set_jpeg = timed_set_jpeg
    live = LiveView(state)
    source = VideoFileSource(video, realtime=True).open()
    grabber = FrameGrabber(source, on_frame=live.on_frame).start()
    scanner = Scanner(grabber, detector, state, AlertManager(DryRunNotifier(log_path=None)),
                      stage=_simulated_stage(), live=live,
                      log_path=os.path.join(results_dir, "screen_test_scan_log.csv"))
    worker = threading.Thread(target=scanner.run, kwargs={"repeat_delay_s": 0}, daemon=True)
    try:
        worker.start()
        time.sleep(seconds)
    finally:
        scanner.stop_event.set()
        worker.join(timeout=30)
        grabber.stop()
        source.close()

    gaps = [b - a for a, b in zip(update_times, update_times[1:])]
    target_fps = min(config.STREAM_FPS, source.fps)
    fps = len(gaps) / (update_times[-1] - update_times[0]) if len(gaps) > 1 else 0.0
    report = {
        "video_fps": source.fps,
        "target_fps": target_fps,
        "display_fps": fps,
        "updates": len(update_times),
        "mean_gap_ms": statistics.mean(gaps) * 1000 if gaps else float("nan"),
        "p95_gap_ms": sorted(gaps)[int(0.95 * (len(gaps) - 1))] * 1000 if gaps else float("nan"),
        "max_gap_ms": max(gaps) * 1000 if gaps else float("nan"),
    }
    # Smooth enough: at least 80 % of the target rate and no freeze longer than half a second.
    report["passed"] = fps >= 0.8 * target_fps and report["max_gap_ms"] <= 500
    if return_gaps:
        report["gaps"] = gaps
    return report


def check_alerts(video, notifier, cases=ALERT_CASES, threshold=config.ALERT_THRESHOLD,
                 results_dir=config.RESULTS_DIR):
    """Run one pass per case and compare when alerts fired with when they should have."""
    state = SharedState()
    source = VideoFileSource(video, realtime=False).open()
    grabber = FrameGrabber(source).start()
    stage = _simulated_stage()
    detector = FixedCountDetector(25)
    # Cooldown off, so every pass at or above the limit should alert.
    alerts = AlertManager(notifier, threshold=threshold, cooldown_s=0)
    scanner = Scanner(grabber, detector, state, alerts, stage=stage, settle_s=0,
                      log_path=os.path.join(results_dir, "screen_test_alert_log.csv"))
    rows = []
    try:
        for n, (target, contaminant) in enumerate(cases, start=1):
            detector.plan_pass(target, contaminant)
            r = scanner.run_pass(n)
            expected = target + contaminant > 0 and is_critical(contaminant / (target + contaminant), threshold)
            rows.append({
                "pass": n, "target": r.target, "contaminant": r.contaminant,
                "contamination_pct": r.ratio * 100, "status": r.status,
                "alert_expected": expected, "alert_fired": r.alert is not None,
                "latency_ms": r.alert.latency_s * 1000 if r.alert else None,
                "ok": expected == (r.alert is not None) and (r.target, r.contaminant) == (target, contaminant),
            })
    finally:
        grabber.stop()
        source.close()
    return {"rows": rows, "passed": all(row["ok"] for row in rows)}


def format_report(smooth, alerts, dry_run):
    lines = ["Screen test", ""]
    if smooth is not None:
        lines += [
            "Live feed smoothness",
            f"  video {smooth['video_fps']:.1f} fps, display target {smooth['target_fps']:.1f} fps",
            f"  display updated at {smooth['display_fps']:.1f} fps ({smooth['updates']} frames)",
            f"  gap between updates: mean {smooth['mean_gap_ms']:.0f} ms, "
            f"95th percentile {smooth['p95_gap_ms']:.0f} ms, longest {smooth['max_gap_ms']:.0f} ms",
            f"  result: {'PASS' if smooth['passed'] else 'FAIL'}",
            "",
        ]
    lines.append(f"Alert timing ({'dry run, nothing emailed' if dry_run else 'real email'})")
    lines.append("  pass  Arthrospira  Chlorella  contamination  status     expected  fired  latency")
    for r in alerts["rows"]:
        latency = f"{r['latency_ms']:.1f} ms" if r["latency_ms"] is not None else "-"
        lines.append(
            f"  {r['pass']:>4}  {r['target']:>11}  {r['contaminant']:>9}  {r['contamination_pct']:>12.2f}%  "
            f"{r['status']:<9}  {'yes' if r['alert_expected'] else 'no':<8}  "
            f"{'yes' if r['alert_fired'] else 'no':<5}  {latency}{'' if r['ok'] else '   <-- MISMATCH'}"
        )
    lines.append(f"  result: {'PASS' if alerts['passed'] else 'FAIL'}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bioscan.screen_test", description=__doc__.split("\n")[0])
    p.add_argument("--video", default=DEFAULT_VIDEO)
    p.add_argument("--model", help="run the real model during the smoothness check (default: stub)")
    p.add_argument("--seconds", type=float, default=10.0, help="length of the smoothness check")
    p.add_argument("--send-email", action="store_true", help="really email the alerts instead of a dry run")
    p.add_argument("--skip-smoothness", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if not os.path.exists(args.video):
        print(f"No video at {args.video}. Make the sample with `python -m bioscan.simulate`.")
        return 2
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    smooth = None
    if not args.skip_smoothness:
        detector = TFLiteDetector(args.model) if args.model else StubDetector()
        print(f"Checking smoothness for {args.seconds:.0f} s...")
        smooth = check_smoothness(args.video, detector, args.seconds)

    if args.send_email:
        notifier = EmailNotifier(EmailSettings.from_env())
    else:
        notifier = DryRunNotifier()
    alerts = check_alerts(args.video, notifier)

    report = format_report(smooth, alerts, dry_run=not args.send_email)
    print(report)
    with open(os.path.join(config.RESULTS_DIR, "screen_test_report.txt"), "w") as fh:
        fh.write(report + "\n")
    passed = alerts["passed"] and (smooth is None or smooth["passed"])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
