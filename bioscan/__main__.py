"""Entry point: python -m bioscan"""

import argparse
import logging
import os
import sys
import threading

from . import config, status
from .alerts import AlertManager, DryRunNotifier, EmailNotifier, EmailSettings
from .camera import CameraError, FrameGrabber, VideoFileSource, WebcamSource
from .detector import StubDetector, TFLiteDetector
from .display import create_app
from .scanner import LiveView, Scanner
from .simulate import SimulatedPicoSerial
from .stage import StageLink, serpentine_stops
from .state import SharedState

log = logging.getLogger("bioscan")


def build_parser():
    p = argparse.ArgumentParser(prog="python -m bioscan",
                                description="Scan a slide for Chlorella in a Spirulina culture.")
    p.add_argument("--camera-index", type=int, default=config.CAMERA_INDEX,
                   help="webcam device index (default %(default)s; or set BIOSCAN_CAMERA_INDEX)")
    p.add_argument("--video", help="play this video file instead of using the webcam")
    p.add_argument("--model", default=config.MODEL_PATH, help="path to the .tflite model")
    p.add_argument("--stub", action="store_true", help="use fake detections instead of the model (demo only)")
    p.add_argument("--no-stage", action="store_true", help="no Pico connected; take every frame in place")
    p.add_argument("--simulate-stage", action="store_true",
                   help="use a simulated Pico (runs the real firmware code, no motors)")
    p.add_argument("--serial-port", default=config.SERIAL_PORT)
    p.add_argument("--dry-run", action="store_true",
                   help="write alerts to results/dry_run_alerts.log instead of emailing")
    p.add_argument("--passes", type=int, default=0, help="number of passes; 0 runs until stopped")
    p.add_argument("--repeat-delay", type=float, default=5.0, help="seconds between passes")
    p.add_argument("--host", default=config.DISPLAY_HOST)
    p.add_argument("--port", type=int, default=config.DISPLAY_PORT)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.stub:
        detector = StubDetector()
        log.warning("Using the stub detector; counts are made up")
    elif not os.path.exists(args.model):
        log.error("No model at %s. Use --model PATH, or --stub for a demo.", args.model)
        return 2
    else:
        detector = TFLiteDetector(args.model)

    stops = serpentine_stops()
    state = SharedState(model_mode=detector.mode, total_stops=len(stops))
    live = LiveView(state)

    try:
        if args.video:
            camera = VideoFileSource(args.video).open()
        else:
            camera = WebcamSource(index=args.camera_index).open()
    except CameraError as exc:
        log.error("%s", exc)
        return 3
    grabber = FrameGrabber(camera, on_frame=live.on_frame).start()

    stage = None
    if not args.no_stage:
        if args.simulate_stage:
            stage = StageLink("simulated", serial_factory=lambda *a: SimulatedPicoSerial())
        else:
            stage = StageLink(args.serial_port)
        stage.ping()
        # A non-zero position means the Pi restarted mid-scan; go back to the start first.
        position = stage.query_position()
        if position != (0, 0):
            log.warning("Stage is at %s, moving it back to the start", position)
            stage.return_to_origin()

    if args.dry_run:
        alerts = AlertManager(DryRunNotifier())
    else:
        alerts = AlertManager(EmailNotifier(EmailSettings.from_env()))
    scanner = Scanner(grabber, detector, state, alerts, stage=stage, stops=stops, live=live)

    def scan():
        try:
            scanner.run(passes=args.passes, repeat_delay_s=args.repeat_delay)
            # Leave the last pass's status up so a "critical" result stays visible.
            state.update(message="scan finished")
        except Exception as exc:
            log.exception("Scan stopped with an error")
            state.update(status=status.ERROR, message=str(exc))

    worker = threading.Thread(target=scan, name="scanner", daemon=True)
    worker.start()
    log.info("Display running at http://%s:%d", args.host, args.port)
    try:
        create_app(state).run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        scanner.stop_event.set()
        worker.join(timeout=30)
        grabber.stop()
        camera.close()
        if stage is not None:
            stage.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
