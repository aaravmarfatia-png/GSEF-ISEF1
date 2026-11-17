"""Entry point: python -m bioscan

With no arguments it reads bioscan.toml and runs unattended (this is what the
systemd service starts). The options below override the file for practice
runs and testing.
"""

import argparse
import logging
import signal
import sys

from .service import Service, setup_logging
from .settings import load_settings

log = logging.getLogger("bioscan")


def build_parser():
    p = argparse.ArgumentParser(prog="python -m bioscan",
                                description="Scan a slide for Chlorella in a Spirulina culture.")
    p.add_argument("--config", help="settings file (default: /etc/bioscan/bioscan.toml, then ./bioscan.toml)")
    p.add_argument("--camera-index", type=int, help="webcam device index")
    p.add_argument("--video", help="play this video file instead of using the webcam")
    p.add_argument("--model", help="path to the .tflite model")
    p.add_argument("--stub", action="store_true", help="use fake detections instead of the model (demo only)")
    p.add_argument("--no-stage", action="store_true", help="no Pico connected; take every frame in place")
    p.add_argument("--simulate-stage", action="store_true",
                   help="use a simulated Pico (runs the real firmware code, no motors)")
    p.add_argument("--serial-port")
    p.add_argument("--dry-run", action="store_true", help="log alerts instead of emailing them")
    p.add_argument("--passes", type=int, default=0, help="stop after this many passes; 0 runs until stopped")
    p.add_argument("--repeat-delay", type=float, help="seconds between passes")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def apply_overrides(settings, args):
    overrides = {
        "camera_index": args.camera_index,
        "model_path": args.model,
        "serial_port": args.serial_port,
        "display_host": args.host,
        "display_port": args.port,
        "interval_minutes": None if args.repeat_delay is None else args.repeat_delay / 60,
    }
    for name, value in overrides.items():
        if value is not None:
            setattr(settings, name, value)
    if args.stub:
        settings.use_stub = True
    if args.no_stage:
        settings.stage_enabled = False
    if args.dry_run:
        settings.dry_run = True
    return settings


def main(argv=None):
    args = build_parser().parse_args(argv)
    settings = apply_overrides(load_settings(args.config), args)
    setup_logging(settings, args.verbose)
    service = Service(settings, video=args.video, simulate_stage=args.simulate_stage)

    def handle_signal(signum, frame):
        log.info("Got signal %d; stopping", signum)
        service.stop()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    return service.run(passes=args.passes)


if __name__ == "__main__":
    sys.exit(main())
