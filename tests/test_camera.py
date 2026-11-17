"""USB webcam capture (cv2.VideoCapture) with a configurable device index."""

import importlib
import pathlib
import threading
import time

import cv2
import pytest

from bioscan import camera, config
from bioscan.camera import CameraError, FrameGrabber, WebcamSource
from fakes import FakeVideoCapture, blank_frame

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_opens_requested_device_index_and_sets_resolution():
    cam = WebcamSource(index=2, width=800, height=600, capture_factory=FakeVideoCapture).open()
    cap = FakeVideoCapture.instances[-1]
    assert cap.index == 2
    assert cap.backend == camera.default_backend()
    assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 800
    assert cap.props[cv2.CAP_PROP_FRAME_HEIGHT] == 600
    assert cap.props[cv2.CAP_PROP_BUFFERSIZE] == 1
    assert cap.reads == config.CAMERA_WARMUP_FRAMES   # warm-up frames discarded
    assert cam.read().shape == (480, 640, 3)
    cam.close()
    assert cap.released


def test_default_index_comes_from_config():
    cam = WebcamSource(capture_factory=FakeVideoCapture)
    assert cam.index == config.CAMERA_INDEX


def test_camera_index_env_override(monkeypatch):
    monkeypatch.setenv("BIOSCAN_CAMERA_INDEX", "3")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.CAMERA_INDEX == 3
    finally:
        monkeypatch.delenv("BIOSCAN_CAMERA_INDEX")
        importlib.reload(config)


def test_negative_index_rejected():
    with pytest.raises(ValueError):
        WebcamSource(index=-1, capture_factory=FakeVideoCapture)


def test_missing_camera_raises_clear_error_and_releases():
    def factory(index, backend):
        return FakeVideoCapture(index, backend, opened=False)

    with pytest.raises(CameraError, match="index 5"):
        WebcamSource(index=5, capture_factory=factory).open()
    assert FakeVideoCapture.instances[-1].released


def test_read_retries_then_raises_when_unplugged():
    def factory(index, backend):
        return FakeVideoCapture(index, backend, frames=[None] * 10)

    cam = WebcamSource(index=0, capture_factory=factory, warmup_frames=0, read_retries=3).open()
    with pytest.raises(CameraError, match="3 times"):
        cam.read()
    assert FakeVideoCapture.instances[-1].reads == 3


def test_read_recovers_from_a_single_dropped_frame():
    good = blank_frame(value=9)

    def factory(index, backend):
        return FakeVideoCapture(index, backend, frames=[None, good])

    cam = WebcamSource(capture_factory=factory, warmup_frames=0, read_retries=3).open()
    assert cam.read() is good


def test_read_before_open_raises():
    with pytest.raises(CameraError):
        WebcamSource(capture_factory=FakeVideoCapture).read()


def test_context_manager_closes():
    with WebcamSource(capture_factory=FakeVideoCapture) as cam:
        assert cam.is_open
    assert not cam.is_open


def test_frame_grabber_fresh_frame_is_newer_than_request():
    cam = WebcamSource(capture_factory=FakeVideoCapture, warmup_frames=0).open()
    seen = []
    grabber = FrameGrabber(cam, on_frame=seen.append).start()
    try:
        before, _ = grabber.latest()
        frame = grabber.fresh_frame(skip=2, timeout=2.0)
        after, _ = grabber.latest()
        assert frame is not None
        assert after >= before + 3
        assert seen                                  # display callback received frames
    finally:
        grabber.stop()


def test_frame_grabber_surfaces_camera_failure():
    class Dead:
        def read(self):
            raise CameraError("unplugged")

    grabber = FrameGrabber(Dead()).start()
    try:
        with pytest.raises(CameraError, match="unplugged"):
            grabber.fresh_frame(timeout=2.0)
    finally:
        grabber.stop()


def test_no_picamera_dependency_anywhere():
    """The system uses a USB webcam only; no picamera/picamera2 imports or requirements."""
    import re

    code_import = re.compile(r"^\s*(import|from)\s+picamera", re.MULTILINE | re.IGNORECASE)
    for path in list((ROOT / "bioscan").rglob("*.py")) + list((ROOT / "pico").rglob("*.py")):
        assert not code_import.search(path.read_text()), path
    for req in ("requirements.txt", "requirements-dev.txt"):
        for line in (ROOT / req).read_text().splitlines():
            assert not line.strip().lower().startswith("picamera"), (req, line)
