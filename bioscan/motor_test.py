"""Practice run for the stage, with an empty slide on it.

    python -m bioscan.motor_test                 # real Pico on /dev/ttyACM0
    python -m bioscan.motor_test --simulate      # no hardware

Before moving anything it checks that every grid stop is inside the Pico's
travel limits, so the stage can't be driven into an edge. Then it visits all
25 stops, comparing where the Pico says it is with where it should be, returns
to the start, and reports the position error. Results go to
results/motor_test.csv.

The Pico counts steps; it can't see where the stage really is. A gear that
slips or backlash won't show up here, so check by eye that the slide ends where
it started.
"""

import argparse
import csv
import logging
import os
import sys
import time

from . import config
from .simulate import SimulatedPicoSerial
from .stage import StageError, StageLink, serpentine_stops


def plan_fits(stops, x_max, y_max):
    """Return the stops that fall outside 0..x_max, 0..y_max (empty list = all fit)."""
    return [(x, y) for x, y in stops if not (0 <= x <= x_max and 0 <= y <= y_max)]


def run_motor_test(stage, stops, settle_s=0.0, sleep=time.sleep):
    """Visit every stop and return to the start. Returns a report dict; never moves outside the limits."""
    stage.ping()
    x_max, y_max = stage.limits()
    outside = plan_fits(stops, x_max, y_max)
    if outside:
        return {"aborted": f"{len(outside)} stops are outside the travel limits "
                           f"(0..{x_max}, 0..{y_max}), e.g. {outside[0]}. Nothing was moved.",
                "passed": False}

    start = stage.query_position()
    if start != (0, 0):
        return {"aborted": f"The Pico reports {start}, not (0, 0). Put the stage on the first grid "
                           "cell and restart the Pico, then try again. Nothing was moved.",
                "passed": False}

    rows = []
    t0 = time.monotonic()
    for i, (x, y) in enumerate(stops, start=1):
        reported = stage.move_to(x, y)
        sleep(settle_s)
        rows.append({"stop": i, "planned_x": x, "planned_y": y,
                     "reported_x": reported[0], "reported_y": reported[1],
                     "error_x": reported[0] - x, "error_y": reported[1] - y})
    final = stage.return_to_origin()
    elapsed = time.monotonic() - t0

    worst = max(abs(r["error_x"]) + abs(r["error_y"]) for r in rows)
    return {
        "aborted": None,
        "rows": rows,
        "limits": (x_max, y_max),
        "final_position": final,
        "return_error": final,           # the start is (0, 0), so the final position is the error
        "worst_stop_error": worst,
        "seconds": elapsed,
        "passed": final == (0, 0) and worst == 0 and len(rows) == len(stops),
    }


def format_report(report, stops, pitch):
    if report["aborted"]:
        return f"Motor test stopped before moving: {report['aborted']}"
    fx, fy = report["return_error"]
    return "\n".join([
        "Motor test",
        f"  grid stops visited: {len(report['rows'])} of {len(stops)} ({pitch} steps per grid cell)",
        f"  travel limits: 0..{report['limits'][0]} x 0..{report['limits'][1]} steps; all stops inside",
        f"  largest error at any stop: {report['worst_stop_error']} steps",
        f"  back at start: Pico reports ({fx}, {fy}); position error {abs(fx) + abs(fy)} steps",
        f"  time: {report['seconds']:.1f} s",
        f"  result: {'PASS' if report['passed'] else 'FAIL'}",
        "",
        "  These numbers come from the Pico's step count. Check by eye that the slide",
        "  is back where it started; gear backlash or skipped steps won't show up here.",
    ])


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bioscan.motor_test", description=__doc__.split("\n")[0])
    p.add_argument("--simulate", action="store_true", help="use the simulated Pico")
    p.add_argument("--serial-port", default=config.SERIAL_PORT)
    p.add_argument("--pitch", type=int, default=config.GRID_PITCH_STEPS, help="steps between grid cells")
    p.add_argument("--settle", type=float, default=config.SETTLE_S, help="pause at each stop (seconds)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.simulate:
        stage = StageLink("simulated", serial_factory=lambda *a: SimulatedPicoSerial())
        args.settle = 0.0
    else:
        stage = StageLink(args.serial_port)
    stops = serpentine_stops(pitch=args.pitch)
    try:
        report = run_motor_test(stage, stops, settle_s=args.settle)
    except StageError as exc:
        print(f"Motor test failed: {exc}")
        return 1
    finally:
        stage.close()

    print(format_report(report, stops, args.pitch))
    if not report["aborted"]:
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        path = os.path.join(config.RESULTS_DIR, "motor_test.csv")
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(report["rows"][0]))
            writer.writeheader()
            writer.writerows(report["rows"])
        print(f"  per-stop positions saved to {path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
