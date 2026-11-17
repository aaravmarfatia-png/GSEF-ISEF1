"""pico/main.py run under CPython with the Pin stand-in."""

import io
import sys

import pytest

from fakes import load_firmware


@pytest.fixture
def fw():
    return load_firmware()


def test_ping_pos_limits(fw):
    assert fw.handle("PING") == "PONG"
    assert fw.handle("POS") == "POS 0 0"
    assert fw.handle("LIMITS") == f"LIMITS {fw.X_MAX} {fw.Y_MAX}"


def test_move_updates_position_and_steps(fw):
    assert fw.handle("MOVE 400 0") == "OK 400 0"
    assert fw.handle("MOVE 0 800") == "OK 400 800"
    assert fw.handle("move -400 -800") == "OK 0 0"
    assert fw.steps_taken == 2400


def test_move_outside_limits_is_rejected_without_motion(fw):
    assert fw.handle("MOVE -1 0") == "ERR LIMIT"
    assert fw.handle(f"MOVE {fw.X_MAX + 1} 0") == "ERR LIMIT"
    assert fw.handle(f"MOVE 0 {fw.Y_MAX + 1}") == "ERR LIMIT"
    assert fw.handle("POS") == "POS 0 0"
    assert fw.steps_taken == 0


def test_limit_edges_are_reachable(fw):
    assert fw.handle(f"MOVE {fw.X_MAX} {fw.Y_MAX}") == f"OK {fw.X_MAX} {fw.Y_MAX}"


@pytest.mark.parametrize("bad", ["MOVE", "MOVE 1", "MOVE a 2", "MOVE 1 2 3", "MOVE 1.5 2"])
def test_parse_errors(fw, bad):
    assert fw.handle(bad) == "ERR PARSE"
    assert fw.steps_taken == 0


def test_unknown_and_blank(fw):
    assert fw.handle("JUMP") == "ERR UNKNOWN"
    assert fw.handle("   ") is None


def test_home_sets_origin(fw):
    fw.handle("MOVE 100 100")
    assert fw.handle("HOME") == "OK 0 0"
    assert fw.handle("POS") == "POS 0 0"


def test_coils_released_after_move_and_phase_sequence(fw):
    fw.handle("MOVE 3 0")
    assert fw.x_phase == 3
    assert all(p.value() == 0 for p in fw.x_pins + fw.y_pins)
    fw.handle("MOVE 7 0")             # phase 3 + 7 = 10 -> 2
    assert fw.x_phase == 2
    fw.handle("MOVE -5 0")            # 2 - 5 = -3 -> 5 (wraps backwards)
    assert fw.x_phase == 5 and fw.x_pos == 5


def test_main_loop_survives_internal_error(fw, monkeypatch):
    def boom(_line):
        raise RuntimeError("x")

    monkeypatch.setattr(fw, "handle", boom)
    monkeypatch.setattr(sys, "stdin", io.StringIO("PING\n"))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    fw.main()
    assert out.getvalue().strip() == "ERR INTERNAL"
