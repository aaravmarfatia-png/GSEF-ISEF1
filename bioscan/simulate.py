"""Stand-ins for hardware, so the system can run with nothing plugged in.

- SimulatedPicoSerial: a serial port whose other end is the real pico/main.py code
- make_sample_video(): writes a synthetic microscope video (not real cells)
"""

import importlib.util
import math
import pathlib
import random

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_firmware():
    """Import a fresh copy of pico/main.py with the step delay turned off."""
    spec = importlib.util.spec_from_file_location("pico_firmware", ROOT / "pico" / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._sleep_ms = lambda ms: None
    return module


class SimulatedPicoSerial:
    def __init__(self, firmware=None, noise=()):
        self.fw = firmware or load_firmware()
        self._rx = list(noise)
        self._tx = b""
        self.sent = []
        self.closed = False
        self.drop_replies = False

    def reset_input_buffer(self):
        self._rx.clear()

    def write(self, data):
        self._tx += data
        while b"\n" in self._tx:
            line, self._tx = self._tx.split(b"\n", 1)
            text = line.decode("ascii")
            self.sent.append(text)
            reply = self.fw.handle(text)
            if reply is not None and not self.drop_replies:
                self._rx.append((reply + "\n").encode("ascii"))
        return len(data)

    def flush(self):
        pass

    def readline(self):
        return self._rx.pop(0) if self._rx else b""

    def close(self):
        self.closed = True


def make_sample_video(path, seconds=10, fps=15, size=(640, 480), seed=1):
    """Write a synthetic field of view: green spiral filaments and small round cells.

    This is only for testing the software. It is not real microscope footage.
    """
    rng = random.Random(seed)
    w, h = size
    filaments = [(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, math.pi), rng.randint(60, 140))
                 for _ in range(18)]
    cells = [(rng.uniform(0, w), rng.uniform(0, h), rng.randint(5, 9)) for _ in range(4)]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"couldn't write video to {path}")
    try:
        for n in range(int(seconds * fps)):
            frame = np.full((h, w, 3), (205, 215, 210), dtype=np.uint8)
            drift = n * 1.5     # slow drift so consecutive frames differ
            for x0, y0, angle, length in filaments:
                pts = []
                for t in range(0, length, 3):
                    x = x0 + drift + t * math.cos(angle) + 4 * math.sin(t / 6)
                    y = y0 + t * math.sin(angle) + 4 * math.cos(t / 6)
                    pts.append((int(x) % w, int(y) % h))
                for a, b in zip(pts, pts[1:]):
                    if abs(a[0] - b[0]) < 20 and abs(a[1] - b[1]) < 20:
                        cv2.line(frame, a, b, (70, 140, 40), 3)
            for x, y, r in cells:
                cv2.circle(frame, (int(x + drift) % w, int(y)), r, (40, 120, 30), -1)
            cv2.putText(frame, "SYNTHETIC SAMPLE", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
            writer.write(frame)
    finally:
        writer.release()


if __name__ == "__main__":
    import sys

    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "samples" / "sample_field.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sample_video(out)
    print(f"Wrote {out}")
