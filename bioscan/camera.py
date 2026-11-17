"""USB webcam capture with OpenCV."""

import logging
import sys
import threading
import time

import cv2

from . import config

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    pass


def default_backend():
    # V4L2 is the most reliable backend for USB webcams on Raspberry Pi OS.
    return cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY


class WebcamSource:
    def __init__(self, index=None, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT,
                 backend=None, capture_factory=cv2.VideoCapture,
                 warmup_frames=config.CAMERA_WARMUP_FRAMES,
                 read_retries=config.CAMERA_READ_RETRIES):
        if index is None:
            index = config.CAMERA_INDEX
        # A device path (e.g. /dev/v4l/by-id/...) stays the same when the webcam is replugged.
        self.index = index if isinstance(index, str) and not index.isdigit() else int(index)
        if isinstance(self.index, int) and self.index < 0:
            raise ValueError(f"camera index must be >= 0, got {self.index}")
        self.width = width
        self.height = height
        self.backend = default_backend() if backend is None else backend
        self._factory = capture_factory
        self._warmup_frames = warmup_frames
        self._read_retries = read_retries
        self._cap = None

    def open(self):
        cap = self._factory(self.index, self.backend)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Couldn't open the webcam at index {self.index}. Check the cable, "
                "run `v4l2-ctl --list-devices`, or pass --camera-index."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # A one-frame buffer means a frame read after a move was really taken after it.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        for _ in range(self._warmup_frames):
            cap.read()
        log.info("Opened webcam %s at %dx%d", self.index, self.width, self.height)
        return self

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_open(self):
        return self._cap is not None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def read(self):
        if self._cap is None:
            raise CameraError("webcam is not open")
        for _ in range(self._read_retries):
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.size:
                return frame
        raise CameraError(f"webcam {self.index} returned no frame {self._read_retries} times in a row")


class VideoFileSource:
    """Plays a video file in place of the webcam, at the file's own frame rate.

    With realtime=False frames come as fast as they can be decoded (for tests).
    """

    def __init__(self, path, loop=True, realtime=True, clock=time.monotonic, sleep=time.sleep):
        self.path = str(path)
        self.loop = loop
        self.realtime = realtime
        self._clock = clock
        self._sleep = sleep
        self._cap = None
        self._period = 0.0
        self._next_time = 0.0
        self.fps = 0.0

    def open(self):
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"Couldn't open video file {self.path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        self._period = 1.0 / self.fps
        self._next_time = self._clock()
        self._cap = cap
        log.info("Playing %s at %.1f fps instead of the webcam", self.path, self.fps)
        return self

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_open(self):
        return self._cap is not None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def read(self):
        if self._cap is None:
            raise CameraError("video is not open")
        ok, frame = self._cap.read()
        if not ok and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            raise CameraError(f"no more frames in {self.path}")
        if self.realtime:
            self._next_time += self._period
            delay = self._next_time - self._clock()
            if delay > 0:
                self._sleep(delay)
            else:
                self._next_time = self._clock()   # fell behind; don't try to catch up in a burst
        return frame


class FrameGrabber:
    """Reads frames continuously in the background.

    The display uses the newest frame for a smooth feed, and the scan loop
    calls fresh_frame() to get one taken after the stage stopped moving.

    Given an `opener` (a function that returns an opened source), the grabber
    reopens the camera every `retry_seconds` after it fails or is unplugged,
    and reports the problem through `on_problem(message)`; `on_problem(None)`
    means it is working again. Without an opener it stops at the first error.
    """

    def __init__(self, source=None, on_frame=None, opener=None, retry_seconds=5.0, on_problem=None):
        self._source = source
        self._on_frame = on_frame
        self._opener = opener
        self._retry_seconds = retry_seconds
        self._on_problem = on_problem
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._error = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._opener is not None and self._source is not None:
            self._source.close()      # the grabber opened it, so it closes it
            self._source = None

    @property
    def healthy(self):
        with self._cond:
            return self._error is None and self._source is not None

    def _fail(self, exc):
        with self._cond:
            first_time = self._error is None or str(self._error) != str(exc)
            self._error = exc
            self._cond.notify_all()
        if first_time:
            log.error("Camera problem: %s", exc)
            if self._on_problem is not None:
                self._on_problem(str(exc))

    def _recovered(self):
        with self._cond:
            was_failing = self._error is not None
            self._error = None
        if was_failing:
            log.info("Camera is working again")
        if self._on_problem is not None:
            self._on_problem(None)

    def _run(self):
        while not self._stop.is_set():
            if self._source is None:
                try:
                    self._source = self._opener()
                except Exception as exc:
                    self._fail(exc)
                    self._stop.wait(self._retry_seconds)
                    continue
                self._recovered()
            try:
                frame = self._source.read()
            except Exception as exc:
                self._fail(exc)
                if self._opener is None:
                    return
                try:
                    self._source.close()
                except Exception:
                    pass
                self._source = None
                self._stop.wait(self._retry_seconds)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
            if self._on_frame is not None:
                self._on_frame(frame)

    def latest(self):
        with self._cond:
            return self._seq, self._frame

    def fresh_frame(self, skip=config.FRESH_FRAMES_AFTER_MOVE, timeout=5.0):
        deadline = time.monotonic() + timeout
        with self._cond:
            target = self._seq + skip + 1
            while self._seq < target:
                if self._error is not None:
                    raise CameraError(f"camera failed: {self._error}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise CameraError("timed out waiting for a webcam frame")
                self._cond.wait(remaining)
            return self._frame
