"""Serial link to the Pico stage firmware (see pico/main.py for the commands)."""

import logging
import time

from . import config

log = logging.getLogger(__name__)


class StageError(RuntimeError):
    pass


def serpentine_stops(rows=config.GRID_ROWS, cols=config.GRID_COLS, pitch=config.GRID_PITCH_STEPS):
    """Absolute (x, y) of every grid cell, alternating direction on each row."""
    stops = []
    for r in range(rows):
        columns = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in columns:
            stops.append((c * pitch, r * pitch))
    return stops


def _open_serial(port, baud, timeout):
    import serial

    return serial.Serial(port, baud, timeout=timeout)


class StageLink:
    def __init__(self, port=config.SERIAL_PORT, baud=config.BAUD,
                 read_timeout=config.SERIAL_READ_TIMEOUT_S, move_timeout=config.MOVE_TIMEOUT_S,
                 serial_factory=_open_serial, clock=time.monotonic):
        self.port = port
        self._serial = serial_factory(port, baud, read_timeout)
        self._move_timeout = move_timeout
        self._clock = clock
        self.position = (0, 0)

    def close(self):
        self._serial.close()

    def _command(self, line, expect, timeout=None):
        """Send a command and return the words of the first reply starting with `expect`."""
        self._serial.reset_input_buffer()
        self._serial.write((line + "\n").encode("ascii"))
        self._serial.flush()
        deadline = self._clock() + (self._move_timeout if timeout is None else timeout)
        while self._clock() < deadline:
            reply = self._serial.readline().decode("ascii", errors="replace").strip()
            if not reply:
                continue
            if reply.startswith("ERR"):
                raise StageError(f"Pico rejected {line!r}: {reply}")
            words = reply.split()
            if words[0] == expect:
                return words
            # Anything else (e.g. boot text) isn't a reply to this command.
            log.debug("Ignoring serial line %r", reply)
        raise StageError(f"no {expect} reply to {line!r} before timeout")

    def _xy(self, words, line):
        try:
            return int(words[1]), int(words[2])
        except (IndexError, ValueError):
            raise StageError(f"bad reply to {line!r}: {' '.join(words)}") from None

    def ping(self, timeout=2.0):
        self._command("PING", "PONG", timeout)

    def query_position(self):
        self.position = self._xy(self._command("POS", "POS", 2.0), "POS")
        return self.position

    def limits(self):
        """The firmware's travel range as (x_max, y_max); the minimum is 0 on both axes."""
        return self._xy(self._command("LIMITS", "LIMITS", 2.0), "LIMITS")

    def home(self):
        self._command("HOME", "OK", 2.0)
        self.position = (0, 0)

    def move(self, dx, dy):
        line = f"MOVE {int(dx)} {int(dy)}"
        self.position = self._xy(self._command(line, "OK"), line)
        return self.position

    def move_to(self, x, y):
        cx, cy = self.position
        if (x, y) == (cx, cy):
            return self.position
        return self.move(x - cx, y - cy)

    def return_to_origin(self):
        """Go back to (0, 0) and return the position the Pico reports."""
        self.move_to(0, 0)
        return self.query_position()
