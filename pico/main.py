"""Stage controller firmware for the Raspberry Pi Pico (MicroPython).

Drives two 28BYJ-48 steppers through ULN2003 boards. Commands arrive one per
line over USB serial:

    PING            -> PONG
    POS             -> POS <x> <y>
    LIMITS          -> LIMITS <x_max> <y_max>
    HOME            -> OK 0 0            (current spot becomes the origin)
    MOVE <dx> <dy>  -> OK <x> <y>        (relative half-steps, X then Y)
                    -> ERR LIMIT         (would leave the travel range; nothing moves)
                    -> ERR PARSE
    anything else   -> ERR UNKNOWN

The position at power-on is (0, 0), so put the stage on the first grid cell
(top-left) before powering up. Moves are checked against the limits before any
motor turns.

Copy this file to the Pico as main.py. On a normal computer it runs with a
stand-in Pin class so it can be tested.
"""

try:
    from machine import Pin
    import utime

    def _sleep_ms(ms):
        utime.sleep_ms(int(ms))

except ImportError:
    import time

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
    _release(x_pins)
    _release(y_pins)
    return True, x_pos, y_pos


def handle(line):
    global x_pos, y_pos
    parts = line.split()
    if not parts:
        return None
    cmd = parts[0].upper()
    if len(parts) == 1:
        if cmd == "PING":
            return "PONG"
        if cmd == "POS":
            return "POS %d %d" % (x_pos, y_pos)
        if cmd == "LIMITS":
            return "LIMITS %d %d" % (X_MAX, Y_MAX)
        if cmd == "HOME":
            x_pos = 0
            y_pos = 0
            return "OK 0 0"
    if cmd == "MOVE":
        if len(parts) != 3:
            return "ERR PARSE"
        try:
            dx = int(parts[1])
            dy = int(parts[2])
        except ValueError:
            return "ERR PARSE"
        ok, x, y = move(dx, dy)
        return "OK %d %d" % (x, y) if ok else "ERR LIMIT"
    return "ERR UNKNOWN"


def main():
    import sys

    _release(x_pins)
    _release(y_pins)
    while True:
        line = sys.stdin.readline()
        if line == "":
            break   # end of input; only happens when testing on a computer
        try:
            reply = handle(line)
        except Exception:
            # A bad command must never stop the firmware.
            reply = "ERR INTERNAL"
        if reply is not None:
            print(reply)


if __name__ == "__main__":
    main()
