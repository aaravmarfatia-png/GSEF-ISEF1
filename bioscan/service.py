"""Runs the scanner unattended: what `python -m bioscan` starts at boot.

It never exits because of missing hardware. A webcam, Pico or model that
isn't there is shown on the display and retried every few seconds; scanning
starts (or resumes) as soon as everything is available. It stops only when
told to (systemd stop or shutdown), and then sends the stage home, turns the
motor coils off and closes its files.
"""

import glob
import json
import logging
import logging.handlers
import os
import shutil
import sys
import threading
import time

from . import status
from .alerts import (AlertManager, AlertQueue, DryRunNotifier, EmailNotifier, EmailSettings,
                     QueueingNotifier)
from .camera import CameraError, FrameGrabber, VideoFileSource, WebcamSource
from .detector import ModelError, MultiModelDetector, StubDetector, TFLiteDetector, plan_models
from .display import create_app
from .scanner import LiveView, Scanner
from .simulate import SimulatedPicoSerial
from .stage import (RECOVERY_UNCERTAIN, PositionStore, StageError, StageLink, find_pico_port,
                    recover_position, serpentine_stops)
from .state import SharedState

log = logging.getLogger("bioscan.service")

QUEUE_RETRY_S = 60      # how often to retry queued alert emails
WAIT_STEP_S = 5         # how often to wake up while waiting between passes
MODEL_SETTLE_S = 2      # a new model file must be unchanged this long before it is loaded


def setup_logging(settings, verbose=False):
    """Log to a rotating file on the SD card, and warnings to stderr (the systemd journal)."""
    log_dir = os.path.join(settings.data_path, "logs")
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "bioscan.log")
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, "_bioscan", False)]:
        root.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=int(settings.log_max_mb * 1024 * 1024), backupCount=settings.log_backups,
        encoding="utf-8")
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.WARNING)
    for handler in (file_handler, console):
        handler.setFormatter(fmt)
        handler._bioscan = True
        root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    # The display asks for /stats twice a second; logging each request would wear out the SD card.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    return path


def free_disk_mb(path):
    return shutil.disk_usage(path).free / (1024 * 1024)


def prune_results(results_dir, keep_months):
    """Delete monthly result files beyond the newest `keep_months`. Returns the files removed."""
    files = sorted(glob.glob(os.path.join(results_dir, "scan_log_????-??.csv")))
    old = files[:-keep_months] if len(files) > keep_months else []
    for path in old:
        os.remove(path)
        log.info("Deleted old results file %s", path)
    return old


def _write_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class Service:
    def __init__(self, settings, video=None, simulate_stage=False, camera_opener=None,
                 serial_factory=None, port_finder=find_pico_port, detector_factory=None,
                 smtp_factory=None, disk_free=free_disk_mb, start_display=True):
        self.s = settings
        self.video = video
        self.simulate_stage = simulate_stage
        self._camera_opener = camera_opener or self._open_camera
        self._serial_factory = serial_factory
        self._port_finder = port_finder
        self._detector_factory = detector_factory or self._load_detector
        self._disk_free = disk_free
        self._start_display_server = start_display
        self.stop_event = threading.Event()
        self._confirm_home = threading.Event()

        data = settings.data_path
        os.makedirs(data, exist_ok=True)
        self.results_dir = os.path.join(data, "results")
        self.results_path = os.path.join(self.results_dir, "scan_log_{month}.csv")
        self.last_result_path = os.path.join(data, "last_result.json")
        self.positions = PositionStore(os.path.join(data, "stage_position.json"))
        self.queue = AlertQueue(os.path.join(data, "alerts", "outbox.json"))

        email_kwargs = {"smtp_factory": smtp_factory} if smtp_factory else {}
        self.email = EmailNotifier(EmailSettings.from_settings(settings), **email_kwargs)
        if settings.dry_run:
            self.notifier = DryRunNotifier(log_path=None)
        else:
            self.notifier = QueueingNotifier(self.email, self.queue)
        self.alerts = AlertManager(self.notifier, threshold=settings.threshold,
                                   cooldown_s=settings.cooldown_minutes * 60,
                                   sample_name=settings.sample_name)

        self.stops = serpentine_stops(pitch=settings.grid_pitch_steps)
        self.state = SharedState(total_stops=len(self.stops))
        self.live = LiveView(self.state)
        self.detector = None
        self.stage = None
        self.stage_uncertain = False
        self.grabber = None
        self._sim_serial = SimulatedPicoSerial() if simulate_stage else None
        self._server = None
        self._last_queue_retry = float("-inf")
        self._loaded_model = None
        self._failed_model = None
        self.passes_done = 0

    # Hardware

    def _open_camera(self):
        if self.video:
            return VideoFileSource(self.video).open()
        return WebcamSource(index=self.s.camera_index, width=self.s.frame_width,
                            height=self.s.frame_height).open()

    def _load_detector(self):
        if self.s.use_stub:
            return StubDetector()
        detectors = [TFLiteDetector(path, conf_threshold=self.s.conf_threshold) for path in self._model_paths()]
        if len(detectors) == 1:
            return detectors[0]
        return MultiModelDetector(detectors, cross_iou=self.s.cross_model_iou)

    def _model_paths(self):
        s = self.s
        return plan_models(s.path(s.model_path),
                           s.path(s.spirulina_path) if s.spirulina_path else "",
                           s.path(s.chlorella_path) if s.chlorella_path else "")

    def _model_file(self):
        """((path, mtime, size), ...) for the model file(s) that should be in use, or None."""
        if self.s.use_stub:
            return None
        try:
            return tuple((p, os.stat(p).st_mtime, os.stat(p).st_size) for p in self._model_paths())
        except (ModelError, OSError):
            return None

    def _still_copying(self, model_files):
        # A file being copied keeps changing. (A finished copy may keep the original's older time.)
        return any(time.time() - mtime < MODEL_SETTLE_S for _, mtime, _ in model_files)

    def _model_changed(self):
        """True once a new or replaced model file has finished copying in."""
        current = self._model_file()
        if current is None or current == self._loaded_model or current == self._failed_model:
            return False
        return not self._still_copying(current)

    def _camera_problem(self, message):
        if message:
            message = f"Webcam: {message}. Retrying every {self.s.retry_seconds:g} s."
        self.state.set_problem("camera", message)

    def ensure_detector(self):
        """Load the model, or a new one dropped into models/. True when a model is ready."""
        if self.detector is not None and not self._model_changed():
            return True
        file_now = self._model_file()
        if self.detector is not None:
            log.info("New model file found; loading %s", ", ".join(f[0] for f in file_now))
        elif file_now is not None and self._still_copying(file_now):
            self.state.set_problem("model", "Model: waiting for the file to finish copying")
            return False
        try:
            detector = self._detector_factory()
        except Exception as exc:
            self._failed_model = file_now
            if self.detector is not None:
                self.state.set_problem("model", f"New model couldn't be used ({exc}); "
                                                "still using the previous one.")
                log.error("Couldn't load the new model, keeping the old one: %s", exc)
                return True
            self.state.set_problem("model", f"Model: {exc}. Checking again every {self.s.retry_seconds:g} s.")
            log.error("Couldn't load the model: %s", exc)
            return False
        self.detector = detector
        self._loaded_model = file_now
        self._failed_model = None
        self.state.set_problem("model", None)
        self.state.update(model_mode=getattr(detector, "mode", "model"))
        describe = getattr(detector, "describe", None)
        log.info("Model ready: %s", describe() if describe else type(detector).__name__)
        warning = getattr(detector, "class_warning", None)
        if warning:
            log.warning("Model: %s", warning)
        return True

    def _connect_stage(self):
        if self.simulate_stage:
            port, factory = "simulated", (lambda *a: self._sim_serial)
        else:
            port = self._port_finder(self.s.serial_port)
            factory = self._serial_factory
        kwargs = {"serial_factory": factory} if factory else {}
        link = StageLink(port, store=self.positions, **kwargs)
        try:
            link.ping()
            x_max, y_max = link.limits()
            outside = [(x, y) for x, y in self.stops if not (0 <= x <= x_max and 0 <= y <= y_max)]
            if outside:
                raise StageError(f"the scan grid doesn't fit the stage limits (0..{x_max}, 0..{y_max}); "
                                 "lower scan.grid_pitch_steps")
            result = recover_position(link, self.positions)
        except Exception:
            link.close()
            raise
        return link, result

    def ensure_stage(self):
        """Connect to the Pico if needed. True when the stage is ready to scan."""
        if not self.s.stage_enabled:
            return True
        if self.stage is not None:
            return not self.stage_uncertain
        try:
            link, result = self._connect_stage()
        except StageError as exc:
            self.state.set_problem("stage", f"Pico: {exc}. Retrying every {self.s.retry_seconds:g} s.")
            log.error("Pico not available: %s", exc)
            return False
        self.stage = link
        log.info("Connected to the Pico on %s", link.port)
        if result == RECOVERY_UNCERTAIN:
            self._set_uncertain(True)
            return False
        self.state.set_problem("stage", None)
        try:
            if link.position != (0, 0):
                log.info("Stage is at %s; moving it back to the start", link.position)
                link.return_to_origin()
            self.state.update(position=list(link.position))
        except StageError as exc:
            self._drop_stage(exc)
            return False
        return True

    def _set_uncertain(self, uncertain):
        self.stage_uncertain = uncertain
        self.state.update(stage_uncertain=uncertain)
        if uncertain:
            log.error("Stage position unknown: the Pico restarted during a move")
            self.state.set_problem(
                "stage", "Power was lost while the stage was moving, so its position is unknown. "
                         "Move the slide back to the start position, then press 'Slide is at start'.")
        else:
            self.state.set_problem("stage", None)

    def _drop_stage(self, exc):
        log.error("Lost the Pico: %s", exc)
        self.state.set_problem("stage", f"Pico: {exc}. Reconnecting every {self.s.retry_seconds:g} s.")
        if self.stage is not None:
            self.stage.close()
        self.stage = None

    def confirm_home(self):
        """Called from the display button once a person has put the slide back at the start."""
        self._confirm_home.set()

    def _handle_confirm_home(self):
        if not self._confirm_home.is_set():
            return
        self._confirm_home.clear()
        if self.stage is None:
            return
        try:
            self.stage.home()
        except StageError as exc:
            self._drop_stage(exc)
            return
        log.info("Slide confirmed at the start position; stage reset to (0, 0)")
        self._set_uncertain(False)

    # Housekeeping

    def housekeeping(self, now=None):
        now = time.monotonic() if now is None else now
        if isinstance(self.notifier, QueueingNotifier) and now - self._last_queue_retry >= QUEUE_RETRY_S:
            self._last_queue_retry = now
            self.notifier.retry()
        self.state.update(queued_alerts=len(self.queue))
        try:
            free = self._disk_free(self.s.data_path)
        except OSError as exc:
            self.state.set_problem("disk", f"Can't check free space: {exc}")
        else:
            if free < self.s.min_free_disk_mb:
                self.state.set_problem("disk", f"Only {free:.0f} MB free on the SD card")
            else:
                self.state.set_problem("disk", None)
        try:
            prune_results(self.results_dir, self.s.keep_result_months)
        except OSError as exc:
            log.error("Couldn't delete old results: %s", exc)

    def _save_last_result(self):
        snap = self.state.snapshot()
        if snap["last_pass"] is None:
            return
        try:
            _write_json(self.last_result_path, {k: snap[k] for k in ("status", "last_pass", "last_alert")})
        except OSError as exc:
            log.error("Couldn't save the last result: %s", exc)

    def _restore_last_result(self):
        """Show the last result from before a restart, so a critical result stays on screen."""
        try:
            with open(self.last_result_path) as fh:
                data = json.load(fh)
            self.state.update(status=data["status"], last_pass=data["last_pass"], last_alert=data["last_alert"])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable %s: %s", self.last_result_path, exc)

    # Start-up check

    def self_check(self):
        checks = []

        def add(name, ok, detail, level="error"):
            checks.append({"name": name, "ok": ok, "level": "ok" if ok else level, "detail": detail})
            (log.info if ok else log.warning)("Self-check %s: %s", name, detail)

        s = self.s
        if s.warnings:
            add("Settings", False, f"{s.source}: " + "; ".join(s.warnings), "warning")
        else:
            add("Settings", True, f"loaded from {s.source}")

        if self.ensure_detector():
            describe = getattr(self.detector, "describe", None)
            detail = describe() if describe else "loaded"
            warning = getattr(self.detector, "class_warning", None)
            if warning:
                add("Model", False, f"{detail}. Note: {warning}", "warning")
            else:
                add("Model", True, detail)
        else:
            add("Model", False, self.state.snapshot()["problems"].get("model", "not loaded"))

        try:
            source = self._camera_opener()
            try:
                frame = source.read()
            finally:
                source.close()
            add("Webcam", True, f"{'video ' + self.video if self.video else 'camera ' + str(s.camera_index)}"
                                f" gives {frame.shape[1]}x{frame.shape[0]} frames")
        except Exception as exc:
            add("Webcam", False, str(exc))

        if not s.stage_enabled:
            add("Pico", True, "stage turned off in settings")
        elif self.ensure_stage():
            add("Pico", True, f"connected on {self.stage.port}, stage at the start")
        else:
            add("Pico", False, self.state.snapshot()["problems"].get("stage", "not connected"))

        try:
            free = self._disk_free(s.data_path)
            add("Disk space", free >= s.min_free_disk_mb, f"{free:.0f} MB free", "warning")
        except OSError as exc:
            add("Disk space", False, str(exc), "warning")

        try:
            probe = os.path.join(s.data_path, ".write_test")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.remove(probe)
            add("Data folder", True, f"writable: {s.data_path}")
        except OSError as exc:
            add("Data folder", False, f"can't write to {s.data_path}: {exc}")

        if s.dry_run:
            add("Email", True, "dry run: alerts are logged, not emailed")
        elif self.email.settings is not None:
            add("Email", True, f"alerts go to {', '.join(self.email.settings.recipients)}"
                               + (f"; {len(self.queue)} queued" if len(self.queue) else ""))
        else:
            add("Email", False, "not set up; alerts show on screen only", "warning")
        return checks

    # Main loop

    def _start_display(self):
        if not self._start_display_server:
            return
        from werkzeug.serving import make_server

        try:
            self._server = make_server(self.s.display_host, self.s.display_port,
                                       create_app(self.state, on_confirm_home=self.confirm_home), threaded=True)
        except OSError as exc:
            log.error("Couldn't start the display on port %d: %s", self.s.display_port, exc)
            return
        threading.Thread(target=self._server.serve_forever, name="display", daemon=True).start()
        log.info("Display running at http://%s:%d", self.s.display_host, self.s.display_port)

    def _scan_once(self, pass_number):
        scanner = Scanner(self.grabber, self.detector, self.state, self.alerts, stage=self.stage,
                          stops=self.stops, live=self.live, settle_s=self.s.settle_seconds,
                          log_path=self.results_path)
        scanner.stop_event = self.stop_event
        try:
            r = scanner.run_pass(pass_number)
        except InterruptedError:
            return False
        except StageError as exc:
            self._drop_stage(exc)
            return False
        except CameraError as exc:
            log.error("Pass %d stopped: %s", pass_number, exc)
            return False
        except Exception as exc:
            log.exception("Pass %d failed", pass_number)
            self.state.set_problem("scan", f"Scan failed: {exc}. Trying again.")
            return False
        log.info("Pass %d: %d Arthrospira, %d Chlorella, %.2f%% contamination (%s)%s",
                 pass_number, r.target, r.contaminant, r.ratio * 100, r.status,
                 f", {r.skipped_frames} frames skipped" if r.skipped_frames else "")
        self.state.set_problem("scan", None)
        self._save_last_result()
        return True

    def _wait(self, seconds):
        deadline = time.monotonic() + seconds
        while not self.stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.stop_event.wait(min(remaining, WAIT_STEP_S))
            self._handle_confirm_home()
            self.housekeeping()

    def run(self, passes=0):
        """Run until stopped (or until `passes` passes have finished, if non-zero)."""
        log.info("BioScan starting (settings: %s)", self.s.source)
        self._start_display()
        self.state.update(activity=status.STARTING)
        self._restore_last_result()
        self.state.update(checks=self.self_check())
        self.grabber = FrameGrabber(opener=self._camera_opener, on_frame=self.live.on_frame,
                                    retry_seconds=self.s.retry_seconds, on_problem=self._camera_problem).start()
        attempt = 0
        try:
            while not self.stop_event.is_set():
                self._handle_confirm_home()
                self.housekeeping()
                ready = [self.ensure_detector(), self.ensure_stage(), self.grabber.healthy]
                if not all(ready):
                    self.state.update(activity=status.PAUSED)
                    self.stop_event.wait(self.s.retry_seconds)
                    continue
                attempt += 1
                if not self._scan_once(attempt):
                    self.stop_event.wait(self.s.retry_seconds)
                    continue
                self.passes_done += 1
                if passes and self.passes_done >= passes:
                    break
                self.state.update(activity=status.WAITING, next_scan=time.time() + self.s.interval_seconds)
                self._wait(self.s.interval_seconds)
        finally:
            self.shutdown()
        return 0

    def stop(self):
        self.stop_event.set()

    def shutdown(self):
        """Send the stage home, turn the coils off and close everything."""
        log.info("Shutting down")
        self.state.update(activity=status.STOPPING)
        if self.stage is not None:
            try:
                if not self.stage_uncertain and self.stage.position != (0, 0):
                    self.stage.return_to_origin()
            except StageError as exc:
                log.error("Couldn't return the stage to the start: %s", exc)
            try:
                self.stage.release()
            except StageError as exc:
                log.error("Couldn't turn the motor coils off: %s", exc)
            self.stage.close()
            self.stage = None
        if self.grabber is not None:
            self.grabber.stop()
        self._save_last_result()
        if self._server is not None:
            self._server.shutdown()
        log.info("Stopped cleanly")
        for handler in logging.getLogger().handlers:
            handler.flush()
