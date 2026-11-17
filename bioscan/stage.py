"""Serial link to the Pico stage firmware (see pico/main.py for the commands)."""

import glob
import json
import logging
import os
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


def find_pico_port(setting="auto", globber=glob.glob):
    """Turn the serial_port setting into a device path.

    "auto" prefers the stable /dev/serial/by-id name, because /dev/ttyACM0 can
    come back as /dev/ttyACM1 after the cable is unplugged and replugged.
    """
    if setting != "auto":
        return setting
    for pattern in ("/dev/serial/by-id/*MicroPython*", "/dev/ttyACM*"):
        found = sorted(globber(pattern))
        if found:
            return found[0]
    raise StageError("no Pico found (nothing at /dev/serial/by-id or /dev/ttyACM*)")


def _open_serial(port, baud, timeout):
    import serial

    return serial.Serial(port, baud, timeout=timeout)


class PositionStore:
    """Keeps the last known stage position on the SD card.

    The Pico forgets its position when it loses power, so after a power cut
    the Pi uses this file to put it right. `moving` is true while a move is in
    progress; if power is lost then, nobody knows where the stage stopped.
    """

    def __init__(self, path):
        self.path = path

    def load(self):
        try:
            with open(self.path) as fh:
                data = json.load(fh)
            return {"boot_id": str(data["boot_id"]), "x": int(data["x"]), "y": int(data["y"]),
                    "moving": bool(data["moving"])}
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable stage position file %s: %s", self.path, exc)
            return None

    def save(self, boot_id, x, y, moving):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"boot_id": boot_id, "x": x, "y": y, "moving": moving}, fh)
            fh.flush()
            os.fsync(fh.fileno())     # must survive a power cut
        os.replace(tmp, self.path)


class StageLink:
    def __init__(self, port=config.SERIAL_PORT, baud=config.BAUD,
                 read_timeout=config.SERIAL_READ_TIMEOUT_S, move_timeout=config.MOVE_TIMEOUT_S,
                 serial_factory=_open_serial, clock=time.monotonic, store=None):
        self.port = port
        try:
            self._serial = serial_factory(port, baud, read_timeout)
        except OSError as exc:
            raise StageError(f"couldn't open {port}: {exc}") from None
        self._move_timeout = move_timeout
        self._clock = clock
        self.store = store
        self.boot_id = None
        self.position = (0, 0)

    def close(self):
        try:
            self._serial.close()
        except OSError:
            pass

    def _command(self, line, expect, timeout=None):
        """Send a command and return the words of the first reply starting with `expect`."""
        try:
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
        except OSError as exc:     # includes serial.SerialException, e.g. cable unplugged
            raise StageError(f"lost connection to the Pico: {exc}") from None
        raise StageError(f"no {expect} reply to {line!r} before timeout")

    def _xy(self, words, line):
        try:
            return int(words[1]), int(words[2])
        except (IndexError, ValueError):
            raise StageError(f"bad reply to {line!r}: {' '.join(words)}") from None

    def save_position(self, moving=False):
        if self.store is not None and self.boot_id is not None:
            self.store.save(self.boot_id, self.position[0], self.position[1], moving)

    def ping(self, timeout=2.0):
        self._command("PING", "PONG", timeout)

    def identify(self):
        self.boot_id = self._command("ID", "ID", 2.0)[1]
        return self.boot_id

    def limits(self):
        """The firmware's travel range as (x_max, y_max); the minimum is 0 on both axes."""
        return self._xy(self._command("LIMITS", "LIMITS", 2.0), "LIMITS")

    def query_position(self):
        self.position = self._xy(self._command("POS", "POS", 2.0), "POS")
        return self.position

    def home(self):
        self._command("HOME", "OK", 2.0)
        self.position = (0, 0)
        self.save_position()

    def set_position(self, x, y):
        line = f"SETPOS {int(x)} {int(y)}"
        self.position = self._xy(self._command(line, "OK", 2.0), line)
        self.save_position()
        return self.position

    def release(self):
        self._command("RELEASE", "OK", 2.0)

    def move(self, dx, dy):
        line = f"MOVE {int(dx)} {int(dy)}"
        self.save_position(moving=True)
        self.position = self._xy(self._command(line, "OK"), line)
        self.save_position()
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


RECOVERY_OK = "ok"
RECOVERY_RESTORED = "restored"
RECOVERY_UNCERTAIN = "uncertain"


def recover_position(link, store):
    """After (re)connecting, make sure the Pi and the Pico agree on where the stage is.

    Returns "ok" if nothing needed fixing, "restored" if the Pico had restarted
    and was told its last known position, or "uncertain" if the Pico restarted
    during a move, so the position can't be known without a person checking.
    """
    saved = store.load() if store is not None else None
    boot_id = link.identify()
    link.query_position()
    if saved is None or saved["boot_id"] == boot_id:
        link.save_position()
        return RECOVERY_OK
    log.warning("The Pico has restarted since the last session")
    if saved["moving"]:
        return RECOVERY_UNCERTAIN
    if (saved["x"], saved["y"]) == (0, 0):
        link.save_position()
        return RECOVERY_OK
    link.set_position(saved["x"], saved["y"])
    log.warning("Told the Pico it is at (%d, %d), where the stage was before the restart",
                saved["x"], saved["y"])
    return RECOVERY_RESTORED
