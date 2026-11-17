"""Retrying and reconnecting when the webcam or Pico is missing or drops out."""

import threading

import pytest

from bioscan.camera import CameraError, FrameGrabber
from bioscan.service import Service
from bioscan.settings import Settings
from bioscan.simulate import SimulatedPicoSerial, load_firmware
from bioscan.stage import (RECOVERY_OK, RECOVERY_RESTORED, RECOVERY_UNCERTAIN, PositionStore,
                           StageError, StageLink, find_pico_port, recover_position)
from fakes import StaticFrames, blank_frame


class FlakySource:
    """Gives `good` frames, then raises, like a webcam being unplugged."""

    def __init__(self, good):
        self.good = good
        self.closed = False

    def read(self):
        if self.good <= 0:
            raise CameraError("unplugged")
        self.good -= 1
        return blank_frame()

    def close(self):
        self.closed = True


def wait_for(condition, timeout=3.0):
    done = threading.Event()
    for _ in range(int(timeout / 0.01)):
        if condition():
            return True
        done.wait(0.01)
    return condition()


def test_grabber_keeps_retrying_until_the_camera_appears():
    attempts = []
    problems = []

    def opener():
        attempts.append(1)
        if len(attempts) < 3:
            raise CameraError("no webcam at index 0")
        return FlakySource(good=10_000)

    grabber = FrameGrabber(opener=opener, retry_seconds=0.01, on_problem=problems.append).start()
    try:
        assert wait_for(lambda: grabber.healthy)
        assert len(attempts) == 3
        assert problems[0] == "no webcam at index 0" and problems[-1] is None
        assert grabber.fresh_frame(timeout=2.0) is not None
    finally:
        grabber.stop()


def test_grabber_reopens_after_unplug():
    sources = []

    def opener():
        sources.append(FlakySource(good=5 if not sources else 10_000))
        return sources[-1]

    grabber = FrameGrabber(opener=opener, retry_seconds=0.01).start()
    try:
        assert wait_for(lambda: len(sources) == 2 and grabber.healthy)
        assert sources[0].closed                       # the dead one was closed before reopening
    finally:
        grabber.stop()
    assert sources[1].closed                           # and the live one is closed on stop


def test_fresh_frame_fails_fast_while_camera_is_down():
    grabber = FrameGrabber(opener=lambda: (_ for _ in ()).throw(CameraError("gone")), retry_seconds=0.01).start()
    try:
        assert wait_for(lambda: not grabber.healthy and grabber._error is not None)
        with pytest.raises(CameraError, match="gone"):
            grabber.fresh_frame(timeout=2.0)
    finally:
        grabber.stop()


def test_find_pico_port_prefers_stable_name():
    names = {"/dev/serial/by-id/*MicroPython*": ["/dev/serial/by-id/usb-MicroPython_Board-if00"],
             "/dev/ttyACM*": ["/dev/ttyACM1"]}
    assert find_pico_port("auto", globber=lambda p: names[p]).endswith("if00")
    assert find_pico_port("auto", globber=lambda p: [] if "by-id" in p else ["/dev/ttyACM1"]) == "/dev/ttyACM1"
    assert find_pico_port("/dev/ttyUSB0") == "/dev/ttyUSB0"
    with pytest.raises(StageError, match="no Pico found"):
        find_pico_port("auto", globber=lambda p: [])


def test_unplugged_cable_becomes_stage_error():
    class Unplugged(SimulatedPicoSerial):
        def write(self, data):
            raise OSError(5, "Input/output error")

    link = StageLink("sim", serial_factory=lambda *a: Unplugged())
    with pytest.raises(StageError, match="lost connection"):
        link.ping()


def test_opening_a_missing_port_becomes_stage_error():
    def missing(*a):
        raise OSError(2, "No such file or directory")

    with pytest.raises(StageError, match="couldn't open"):
        StageLink("/dev/ttyACM0", serial_factory=missing)


def _link(fw, store):
    serial = SimulatedPicoSerial(fw)
    return StageLink("sim", serial_factory=lambda *a: serial, store=store)


def test_recovery_same_pico_trusts_its_position(tmp_path):
    store = PositionStore(str(tmp_path / "pos.json"))
    fw = load_firmware()
    link = _link(fw, store)
    assert recover_position(link, store) == RECOVERY_OK
    link.move_to(800, 400)
    again = _link(fw, store)                          # Pi reconnects; Pico kept power
    assert recover_position(again, store) == RECOVERY_OK
    assert again.position == (800, 400)


def test_recovery_restores_position_after_pico_restart(tmp_path):
    store = PositionStore(str(tmp_path / "pos.json"))
    link = _link(load_firmware(), store)
    recover_position(link, store)
    link.move_to(1200, 400)
    restarted = load_firmware()                        # new boot id, position reset to 0, 0
    again = _link(restarted, store)
    assert recover_position(again, store) == RECOVERY_RESTORED
    assert (restarted.x_pos, restarted.y_pos) == (1200, 400)
    assert again.return_to_origin() == (0, 0)


def test_recovery_is_uncertain_if_power_was_lost_mid_move(tmp_path):
    store = PositionStore(str(tmp_path / "pos.json"))
    link = _link(load_firmware(), store)
    recover_position(link, store)
    store.save(link.boot_id, 400, 0, moving=True)      # the Pi died while waiting for a move to finish
    again = _link(load_firmware(), store)
    assert recover_position(again, store) == RECOVERY_UNCERTAIN


def test_service_keeps_retrying_the_pico_and_shows_why(tmp_path):
    finds = []

    def finder(setting):
        finds.append(1)
        if len(finds) < 3:
            raise StageError("no Pico found")
        return "sim"

    serial = SimulatedPicoSerial()
    service = Service(Settings(data_dir=str(tmp_path)), start_display=False, port_finder=finder,
                      serial_factory=lambda *a: serial)
    assert not service.ensure_stage()
    assert "no Pico found" in service.state.snapshot()["problems"]["stage"]
    assert not service.ensure_stage()
    assert service.ensure_stage()
    assert "stage" not in service.state.snapshot()["problems"]


def test_service_drops_and_reconnects_the_pico_after_a_failed_pass(tmp_path):
    serial = SimulatedPicoSerial()
    service = Service(Settings(data_dir=str(tmp_path), use_stub=True, settle_seconds=0), start_display=False,
                      port_finder=lambda s: "sim", serial_factory=lambda *a: serial)
    service.grabber = StaticFrames()
    assert service.ensure_detector() and service.ensure_stage()
    serial.drop_replies = True                         # the Pico stops answering mid-pass
    service.stage._move_timeout = 0.05
    assert service._scan_once(1) is False
    assert service.stage is None and "Pico" in service.state.snapshot()["problems"]["stage"]
    serial.drop_replies = False
    assert service.ensure_stage()                      # reconnects, and the stage goes back to the start
    assert (serial.fw.x_pos, serial.fw.y_pos) == (0, 0)


def test_firmware_new_commands():
    fw = load_firmware()
    assert fw.handle("ID") == "ID " + fw.BOOT_ID and len(fw.BOOT_ID) == 6
    assert fw.handle("SETPOS 400 800") == "OK 400 800" and fw.steps_taken == 0
    assert fw.handle("SETPOS 9999 0") == "ERR LIMIT"
    assert fw.handle("SETPOS x 0") == "ERR PARSE"
    fw.x_pins[0].value(1)
    assert fw.handle("RELEASE") == "OK 400 800"
    assert all(p.value() == 0 for p in fw.x_pins + fw.y_pins)


def test_firmware_line_buffer_discards_a_fragment_left_by_a_dropped_connection():
    fw = load_firmware()
    buf = fw.LineBuffer(stale_ms=2000)
    for ch in "MOVE 4":                                # the Pi disconnects mid-command
        assert buf.feed(ch, 0) is None
    buf.expire(5000)
    assert buf.pending == ""
    line = None
    for ch in "PING\n":                                # after reconnecting
        line = buf.feed(ch, 5001) or line
    assert line == "PING"
    for ch in "X" * 200 + "\n":                        # garbage can't grow without limit
        buf.feed(ch, 6000)
    assert buf.pending == ""
