"""Pi <-> Pico serial link, with the serial port wired to the real firmware logic."""

import pytest

from bioscan import config
from bioscan.stage import StageError, StageLink, serpentine_stops
from fakes import FirmwareSerial


def make_link(ser=None, **kw):
    ser = ser or FirmwareSerial()
    return StageLink("/dev/fake", serial_factory=lambda *a: ser, **kw), ser


def test_serpentine_has_25_unique_stops_starting_at_origin():
    stops = serpentine_stops(5, 5, 400)
    assert len(stops) == 25 == len(set(stops))
    assert stops[0] == (0, 0)
    assert stops[:6] == [(0, 0), (400, 0), (800, 0), (1200, 0), (1600, 0), (1600, 400)]
    # neighbouring stops are exactly one cell apart (no long jumps)
    for (x1, y1), (x2, y2) in zip(stops, stops[1:]):
        assert abs(x2 - x1) + abs(y2 - y1) == 400


def test_default_grid_fits_inside_firmware_limits():
    from fakes import load_firmware

    fw = load_firmware()
    for x, y in serpentine_stops():
        assert fw.within_limits(x, y)
    assert config.GRID_ROWS * config.GRID_COLS == 25


def test_ping_move_and_position():
    link, ser = make_link()
    link.ping()
    assert link.move_to(400, 800) == (400, 800)
    assert ser.sent[-1] == "MOVE 400 800"
    assert link.query_position() == (400, 800)


def test_return_to_origin_reports_firmware_position():
    link, _ = make_link()
    link.move_to(1600, 1600)
    assert link.return_to_origin() == (0, 0)


def test_move_to_same_position_sends_nothing():
    link, ser = make_link()
    link.move_to(0, 0)
    assert ser.sent == []


def test_limit_error_raises_and_position_unchanged():
    link, _ = make_link()
    with pytest.raises(StageError, match="ERR LIMIT"):
        link.move(-10, 0)
    assert link.query_position() == (0, 0)


def test_stray_boot_text_is_ignored():
    ser = FirmwareSerial()
    link, _ = make_link(ser)
    ser._rx.append(b"MicroPython v1.24 banner\n")
    ser.reset_input_buffer = lambda: None   # keep the noise in the buffer
    link.ping()


def test_timeout_when_pico_silent():
    ser = FirmwareSerial()
    ser.drop_replies = True
    t = [0.0]

    def clock():
        t[0] += 0.5
        return t[0]

    link, _ = make_link(ser, clock=clock, move_timeout=3.0)
    with pytest.raises(StageError, match="timeout"):
        link.move(10, 10)
