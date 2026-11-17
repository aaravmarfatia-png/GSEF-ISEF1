"""Stage controller firmware for the Raspberry Pi Pico (MicroPython).

Drives two 28BYJ-48 steppers through ULN2003 boards. Commands arrive one per
line over USB serial:

    PING            -> PONG
    ID              -> ID <boot id>      (changes every time the Pico starts)
    POS             -> POS <x> <y>
    LIMITS          -> LIMITS <x_max> <y_max>
    HOME            -> OK 0 0            (current spot becomes the origin)
    MOVE <dx> <dy>  -> OK <x> <y>        (relative half-steps, X then Y)
                    -> ERR LIMIT         (would leave the travel range; nothing moves)
                    -> ERR PARSE
    SETPOS <x> <y>  -> OK <x> <y>        (tell the Pico where it is after a restart; no motion)
    RELEASE         -> OK <x> <y>        (turn all motor coils off)
    anything else   -> ERR UNKNOWN

The position at power-on is (0, 0), so put the stage on the first grid cell
(top-left) before powering up. Moves are checked against the limits before any
motor turns.

Save this file on the Pico as main.py so it runs at power-up
(deploy/flash_pico.sh does this). On a normal computer it runs with a
stand-in Pin class so it can be tested.
"""

import random

try:
    from machine import Pin
    import utime

    ON_PICO = True

    def _sleep_ms(ms):
        utime.sleep_ms(int(ms))

    def _ticks_ms():
        return utime.ticks_ms()

    def _ticks_diff(a, b):
        return utime.ticks_diff(a, b)

except ImportError:
    import time

    ON_PICO = False

    class Pin:
        OUT = 1

        def __init__(self, pin_id, mode=1):
            self.pin_id = pin_id
            self._value = 0

        def value(self, v=None):
            if v is None:
                return self._value
            self._value = 1 if v else 0

    def _sleep_ms(ms):
        time.sleep(ms / 1000.0)

    def _ticks_ms():
        return int(time.monotonic() * 1000)

    def _ticks_diff(a, b):
        return a - b


# ULN2003 IN1..IN4
X_PINS = (2, 3, 4, 5)
Y_PINS = (6, 7, 8, 9)

HALF_STEP = (
    (1, 0, 0, 0), (1, 1, 0, 0), (0, 1, 0, 0), (0, 1, 1, 0),
    (0, 0, 1, 0), (0, 0, 1, 1), (0, 0, 0, 1), (1, 0, 0, 1),
)

# The 5x5 grid at a 400-step pitch spans 0..1600 on each axis.
X_MAX = 2000
Y_MAX = 2000
STEP_DELAY_MS = 2   # the 28BYJ-48 starts skipping steps at around 1.2 ms on 5 V

# Lets the Pi tell a restarted Pico (position reset to 0, 0) from one that kept running.
BOOT_ID = "%06x" % random.getrandbits(24)

x_pins = [Pin(p, Pin.OUT) for p in X_PINS]
y_pins = [Pin(p, Pin.OUT) for p in Y_PINS]

x_pos = 0
y_pos = 0
x_phase = 0
y_phase = 0
steps_taken = 0


def _set_coils(pins, phase):
    for pin, level in zip(pins, HALF_STEP[phase]):
        pin.value(level)


def _release(pins):
    # Turn the coils off between moves so the motors don't heat up.
    for pin in pins:
        pin.value(0)


def release_all():
    _release(x_pins)
    _release(y_pins)


def _step_axis(pins, phase, steps):
    global steps_taken
    direction = 1 if steps > 0 else -1
    for _ in range(abs(steps)):
        phase = (phase + direction) % 8
        _set_coils(pins, phase)
        steps_taken += 1
        _sleep_ms(STEP_DELAY_MS)
    return phase


def within_limits(x, y):
    return 0 <= x <= X_MAX and 0 <= y <= Y_MAX


def move(dx, dy):
    global x_pos, y_pos, x_phase, y_phase
    if not within_limits(x_pos + dx, y_pos + dy):
        return False, x_pos, y_pos
    x_phase = _step_axis(x_pins, x_phase, dx)
    x_pos += dx
    y_phase = _step_axis(y_pins, y_phase, dy)
    y_pos += dy
    release_all()
    return True, x_pos, y_pos


def _two_ints(parts):
    if len(parts) != 3:
        return None
    try:
        return int(parts[1]), int(parts[2])
    except ValueError:
        return None


def handle(line):
    global x_pos, y_pos
    parts = line.split()
    if not parts:
        return None
    cmd = parts[0].upper()
    if len(parts) == 1:
        if cmd == "PING":
            return "PONG"
        if cmd == "ID":
            return "ID " + BOOT_ID
        if cmd == "POS":
            return "POS %d %d" % (x_pos, y_pos)
        if cmd == "LIMITS":
            return "LIMITS %d %d" % (X_MAX, Y_MAX)
        if cmd == "HOME":
            x_pos = 0
            y_pos = 0
            return "OK 0 0"
        if cmd == "RELEASE":
            release_all()
            return "OK %d %d" % (x_pos, y_pos)
    if cmd == "MOVE":
        values = _two_ints(parts)
        if values is None:
            return "ERR PARSE"
        ok, x, y = move(*values)
        return "OK %d %d" % (x, y) if ok else "ERR LIMIT"
    if cmd == "SETPOS":
        values = _two_ints(parts)
        if values is None:
            return "ERR PARSE"
        if not within_limits(*values):
            return "ERR LIMIT"
        x_pos, y_pos = values
        return "OK %d %d" % (x_pos, y_pos)
    return "ERR UNKNOWN"


class LineBuffer:
    """Builds command lines one character at a time.

    If the Pi disconnects halfway through a command, the leftover fragment is
    thrown away after `stale_ms`, so it can't corrupt the next command after
    the Pi reconnects.
    """

    def __init__(self, stale_ms=2000, max_len=64):
        self.stale_ms = stale_ms
        self.max_len = max_len
        self._chars = []
        self._last = 0

    def feed(self, ch, now):
        self.expire(now)
        self._last = now
        if ch in ("\n", "\r"):
            line = "".join(self._chars)
            self._chars = []
            return line if line.strip() else None
        if len(self._chars) < self.max_len:
            self._chars.append(ch)
        return None

    def expire(self, now):
        if self._chars and _ticks_diff(now, self._last) > self.stale_ms:
            self._chars = []

    @property
    def pending(self):
        return "".join(self._chars)


def respond(line):
    try:
        reply = handle(line)
    except Exception:
        # A bad command must never stop the firmware.
        reply = "ERR INTERNAL"
    if reply is not None:
        print(reply)


def serve_forever():
    """Runs on the Pico. Never returns, so the Pi can disconnect and reconnect at any time."""
    import sys
    import select

    poller = select.poll()
    poller.register(sys.stdin, select.POLLIN)
    buffer = LineBuffer()
    while True:
        if poller.poll(500):
            ch = sys.stdin.read(1)
            line = buffer.feed(ch, _ticks_ms())
            if line is not None:
                respond(line)
        else:
            buffer.expire(_ticks_ms())


def main():
    import sys

    release_all()
    if ON_PICO:
        serve_forever()
    # On a computer (tests), read lines until the input ends.
    while True:
        line = sys.stdin.readline()
        if line == "":
            break
        respond(line)


if __name__ == "__main__":
    main()
