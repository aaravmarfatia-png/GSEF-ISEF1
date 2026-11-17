"""State shared between the scan thread and the display."""

import threading
import time

from . import status


class SharedState:
    def __init__(self, model_mode="model", total_stops=25):
        self._lock = threading.Lock()
        self._jpeg = None
        self._data = {
            "status": status.IDLE,
            "activity": status.IDLE,
            "model_mode": model_mode,
            "pass_number": 0,
            "stop_index": 0,
            "total_stops": total_stops,
            "position": [0, 0],
            "live_target": 0,
            "live_contaminant": 0,
            "live_ratio": 0.0,
            "last_pass": None,
            "last_alert": None,
            "message": "",
            "problems": {},          # component -> message, e.g. {"camera": "unplugged"}
            "checks": [],            # start-up self-check results
            "queued_alerts": 0,
            "stage_uncertain": False,
            "next_scan": None,
            "updated": time.time(),
        }

    def update(self, **fields):
        with self._lock:
            # Catch typos in field names instead of silently adding new keys.
            unknown = set(fields) - set(self._data)
            if unknown:
                raise KeyError(f"unknown state field(s): {sorted(unknown)}")
            if "status" in fields:
                fields["status"] = status.safe_status(fields["status"])
            if "activity" in fields:
                fields["activity"] = status.safe_activity(fields["activity"])
            self._data.update(fields)
            self._data["updated"] = time.time()

    def set_problem(self, component, message):
        """Show (or with message=None, clear) a hardware problem on the display."""
        with self._lock:
            problems = dict(self._data["problems"])
            if message:
                problems[component] = message
            else:
                problems.pop(component, None)
            self._data["problems"] = problems
            self._data["updated"] = time.time()

    def snapshot(self):
        with self._lock:
            return dict(self._data)

    def set_jpeg(self, jpeg):
        with self._lock:
            self._jpeg = jpeg

    def get_jpeg(self):
        with self._lock:
            return self._jpeg
