"""A malformed model output tensor is logged and that frame is skipped; the scan keeps going."""

import logging

import numpy as np

from bioscan.alerts import AlertManager
from bioscan.detector import TFLiteDetector
from bioscan.scanner import Scanner
from bioscan.state import SharedState
from fakes import FakeInterpreter, StaticFrames


class SwitchingInterpreter(FakeInterpreter):
    """Returns a malformed tensor on chosen calls and a valid one otherwise."""

    def __init__(self, good, bad, bad_calls):
        super().__init__(good)
        self.good, self.bad, self.bad_calls = good, bad, bad_calls

    def get_tensor(self, index):
        return self.bad if self.invocations in self.bad_calls else self.good


def test_malformed_tensor_is_skipped_without_crashing(tmp_path, caplog):
    # one Chlorella per good frame, YOLOv8 layout [1, 6, 1]
    good = np.array([[160, 160, 32, 32, 0.0, 0.95]], dtype=np.float32).T[np.newaxis, ...]
    bad = np.zeros((1, 9, 9), dtype=np.float32)     # matches no known layout
    interp = SwitchingInterpreter(good, bad, bad_calls={2, 5})
    detector = TFLiteDetector("unused.tflite", interpreter_factory=lambda path: interp)

    with caplog.at_level(logging.ERROR, logger="bioscan.detector"):
        assert detector.detect(StaticFrames().frame) is not None     # call 1: good
        assert detector.detect(StaticFrames().frame) is None         # call 2: malformed
    assert "Skipping frame" in caplog.text

    scanner = Scanner(StaticFrames(), detector, SharedState(), AlertManager(notifier=None, threshold=2.0),
                      stops=[(0, 0)] * 5, log_path=str(tmp_path / "log.csv"), sleep=lambda s: None)
    result = scanner.run_pass(1)                 # calls 3..7; call 5 is malformed
    assert result.skipped_frames == 1
    assert result.contaminant == 4               # the skipped frame added nothing
    assert "skipped_frames" in (tmp_path / "log.csv").read_text().splitlines()[0]
