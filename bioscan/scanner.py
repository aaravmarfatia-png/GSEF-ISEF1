"""The scan loop.

One pass visits all 25 grid stops. At each stop the stage moves, settles, a
fresh frame is taken and the detected cells are added to the totals. After
the last stop the stage goes back to its start, the pass result is final,
and the alert manager decides whether to send an email.
"""

import csv
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2

from . import config, status
from .alerts import AlertRecord
from .counting import CellCounts
from .detector import annotate
from .stage import serpentine_stops

log = logging.getLogger(__name__)

LOG_FIELDS = [
    "pass", "start_time", "consensus_time", "target", "contaminant", "contamination_pct",
    "status", "alert", "emailed", "alert_latency_s", "return_error_x", "return_error_y", "model_mode",
    "skipped_frames",
]


class LiveView:
    """Encodes webcam frames as JPEGs for the display, at most `fps` times a second."""

    def __init__(self, state, fps=config.STREAM_FPS, quality=config.JPEG_QUALITY, clock=time.monotonic):
        self._state = state
        self._period = 1.0 / fps
        self._quality = quality
        self._clock = clock
        self._last = float("-inf")
        self.detections = ()

    def on_frame(self, frame):
        now = self._clock()
        # Allow frames a little early: a 15 fps camera never delivers exactly every
        # 1/15 s, and a strict check would drop every other frame.
        if now - self._last < 0.75 * self._period:
            return
        self._last = now
        img = annotate(frame, self.detections) if self.detections else frame
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if ok:
            self._state.set_jpeg(buf.tobytes())


@dataclass
class PassResult:
    pass_number: int
    target: int
    contaminant: int
    ratio: float
    status: str
    start_time: float
    consensus_time: float
    return_error: Optional[tuple]
    alert: Optional[AlertRecord]
    skipped_frames: int = 0


class Scanner:
    """Runs scan passes.

    `frames` needs a fresh_frame() method and `detector` a detect(frame) method.
    With stage=None every frame is taken in place (no Pico connected).
    """

    def __init__(self, frames, detector, state, alerts, stage=None, stops=None, live=None,
                 settle_s=config.SETTLE_S,
                 log_path=os.path.join(config.RESULTS_DIR, config.SCAN_LOG_CSV),
                 sleep=time.sleep, clock=time.time):
        self.frames = frames
        self.detector = detector
        self.state = state
        self.alerts = alerts
        self.stage = stage
        self.stops = list(stops) if stops is not None else serpentine_stops()
        self.live = live
        self.settle_s = settle_s
        self.log_path = log_path
        self._sleep = sleep
        self._clock = clock
        self.stop_event = threading.Event()

    def run_pass(self, pass_number):
        counts = CellCounts()
        start = self._clock()
        self.state.update(activity=status.SCANNING, pass_number=pass_number, stop_index=0,
                          live_target=0, live_contaminant=0, live_ratio=0.0, message="")
        return_error = None
        skipped = 0
        try:
            for i, (x, y) in enumerate(self.stops, start=1):
                if self.stop_event.is_set():
                    raise InterruptedError("scan stopped")
                self._show_boxes(())
                if self.stage is not None:
                    self.stage.move_to(x, y)
                    self._sleep(self.settle_s)
                frame = self.frames.fresh_frame()
                detections = self.detector.detect(frame)
                if detections is None:
                    skipped += 1    # undecodable model output; already logged by the detector
                else:
                    counts.add(detections)
                    self._show_boxes(tuple(detections))
                self.state.update(
                    stop_index=i,
                    position=list(self.stage.position) if self.stage is not None else [x, y],
                    live_target=counts.target,
                    live_contaminant=counts.contaminant,
                    live_ratio=counts.ratio,
                )
        finally:
            # Send the stage home even if the pass failed part-way through.
            if self.stage is not None:
                return_error = self.stage.return_to_origin()
                self.state.update(position=list(return_error))
                if return_error != (0, 0):
                    log.error("Stage didn't get back to the start; the Pico reports %s", return_error)

        consensus = self._clock()
        alert = self.alerts.evaluate(pass_number, counts.target, counts.contaminant,
                                     counts.ratio, consensus, self.state.get_jpeg())
        result = PassResult(pass_number, counts.target, counts.contaminant, counts.ratio,
                            counts.status(self.alerts.threshold), start, consensus,
                            return_error, alert, skipped)
        self._publish(result)
        self._log(result)
        return result

    def _show_boxes(self, detections):
        if self.live is not None:
            self.live.detections = detections

    def _publish(self, r):
        fields = {
            "status": r.status,
            "last_pass": {"pass": r.pass_number, "target": r.target,
                          "contaminant": r.contaminant, "ratio": r.ratio},
        }
        if r.alert is not None:
            when = time.strftime("%H:%M:%S", time.localtime(r.alert.alert_time))
            sent = "emailed" if r.alert.emailed else "email not sent"
            fields["last_alert"] = {"text": f"{r.ratio * 100:.2f}% at {when} ({sent})",
                                    "emailed": r.alert.emailed}
        self.state.update(**fields)

    def _log(self, r):
        if not self.log_path:
            return
        # A "{month}" in the path starts a new file each month, so old months can be deleted.
        path = self.log_path.replace("{month}", time.strftime("%Y-%m", time.localtime(r.consensus_time)))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "pass": r.pass_number,
                "start_time": f"{r.start_time:.3f}",
                "consensus_time": f"{r.consensus_time:.3f}",
                "target": r.target,
                "contaminant": r.contaminant,
                "contamination_pct": f"{r.ratio * 100:.4f}",
                "status": r.status,
                "alert": int(r.alert is not None),
                "emailed": int(bool(r.alert and r.alert.emailed)),
                "alert_latency_s": f"{r.alert.latency_s:.3f}" if r.alert else "",
                "return_error_x": r.return_error[0] if r.return_error else "",
                "return_error_y": r.return_error[1] if r.return_error else "",
                "model_mode": getattr(self.detector, "mode", "model"),
                "skipped_frames": r.skipped_frames,
            })

    def run(self, passes=0, repeat_delay_s=5.0):
        """Run `passes` passes, or keep going until stopped if passes is 0."""
        n = 0
        while not self.stop_event.is_set() and (passes == 0 or n < passes):
            n += 1
            try:
                r = self.run_pass(n)
            except InterruptedError:
                break
            log.info("Pass %d: %d Arthrospira, %d Chlorella, %.2f%% contamination (%s)",
                     n, r.target, r.contaminant, r.ratio * 100, r.status)
            if r.skipped_frames:
                log.warning("Pass %d skipped %d of %d frames", n, r.skipped_frames, len(self.stops))
            if passes == 0 or n < passes:
                self.stop_event.wait(repeat_delay_s)
