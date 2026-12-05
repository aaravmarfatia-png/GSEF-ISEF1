import numpy as np
import pytest

from bioscan.detector import StubDetector, TFLiteDetector, decode_output
from fakes import FakeInterpreter, blank_frame


def v8_tensor(preds):
    return np.array(preds, dtype=np.float32).T[np.newaxis, ...]


def test_yolov8_layout_decodes_and_scales_to_frame():
    raw = v8_tensor([(160, 160, 32, 32, 0.9, 0.1),
                     (80, 80, 16, 16, 0.05, 0.8)])
    dets = decode_output(raw, None, orig_w=640, orig_h=480, input_size=320)
    assert sorted(d.class_id for d in dets) == [0, 1]
    target = next(d for d in dets if d.class_id == 0)
    assert (target.x1, target.y1, target.x2, target.y2) == (288, 216, 352, 264)
    assert target.confidence == pytest.approx(0.9)


def test_yolov8_normalised_coordinates():
    raw = v8_tensor([(0.5, 0.5, 0.1, 0.1, 0.95, 0.0)])
    (d,) = decode_output(raw, None, orig_w=320, orig_h=320, input_size=320)
    assert (d.x1, d.y1, d.x2, d.y2) == (144, 144, 176, 176)


def test_yolov5_layout_uses_objectness():
    raw = np.array([[[100, 100, 20, 20, 0.9, 0.1, 0.9],
                     [200, 200, 20, 20, 0.4, 0.9, 0.1]]],
                   dtype=np.float32)
    dets = decode_output(raw, None, 320, 320, input_size=320)
    assert len(dets) == 1 and dets[0].class_id == 1
    assert dets[0].confidence == pytest.approx(0.81)


def test_confidence_threshold_filters_everything():
    raw = v8_tensor([(100, 100, 20, 20, 0.2, 0.3)])
    assert decode_output(raw, None, 320, 320, input_size=320) == []


def test_nms_merges_overlapping_boxes():
    raw = v8_tensor([(100, 100, 40, 40, 0.9, 0.0),
                     (102, 101, 40, 40, 0.8, 0.0),
                     (250, 250, 40, 40, 0.7, 0.0)])
    dets = decode_output(raw, None, 320, 320, input_size=320)
    assert len(dets) == 2


def test_int8_output_is_dequantized():
    scale, zp = 1 / 255, -128
    floats = np.array([[0.5, 0.5, 0.1, 0.1, 0.9, 0.0]], dtype=np.float32).T
    q = np.clip(np.round(floats / scale + zp), -128, 127).astype(np.int8)[np.newaxis, ...]
    (d,) = decode_output(q, (scale, zp), 320, 320, input_size=320)
    assert d.class_id == 0 and d.confidence == pytest.approx(0.9, abs=0.01)


def test_empty_prediction_set():
    assert decode_output(np.zeros((1, 6, 0), np.float32), None, 320, 320) == []


def test_unsupported_shape_raises_value_error():
    with pytest.raises(ValueError):
        decode_output(np.zeros((1, 9, 9), np.float32), None, 320, 320)


def test_tflite_detector_quantizes_input_and_decodes():
    out = v8_tensor([(160, 160, 32, 32, 0.0, 0.95)])
    interp = FakeInterpreter(out)
    det = TFLiteDetector("unused.tflite", interpreter_factory=lambda path: interp)
    dets = det.detect(blank_frame(640, 480, value=255))
    assert interp.invocations == 1
    assert interp.last_input.shape == (1, 320, 320, 3)
    assert interp.last_input.dtype == np.int8
    assert int(interp.last_input.max()) == 127
    assert [d.class_id for d in dets] == [1]


def test_tflite_detector_accepts_channels_first_input():
    out = v8_tensor([(160, 160, 32, 32, 0.0, 0.95)])
    interp = FakeInterpreter(out, channels_first=True)
    det = TFLiteDetector("unused.tflite", interpreter_factory=lambda path: interp)
    frame = blank_frame(640, 480, value=255)
    frame[:, :, 0] = 0
    dets = det.detect(frame)
    assert interp.last_input.shape == (1, 3, 320, 320)
    assert (det.input_w, det.input_h) == (320, 320)
    assert interp.last_input[0, :, 160, 160].tolist() == [127, 127, -128]
    assert [d.class_id for d in dets] == [1]


def test_tflite_detector_rejects_unknown_input_layout():
    out = v8_tensor([(160, 160, 32, 32, 0.0, 0.95)])
    interp = FakeInterpreter(out)
    interp.input_details[0]["shape"] = np.array([1, 320, 320, 4])
    with pytest.raises(Exception, match=r"\[1, H, W, 3\] or \[1, 3, H, W\]"):
        TFLiteDetector("unused.tflite", interpreter_factory=lambda path: interp)


def test_stub_detector_is_deterministic_and_labelled():
    a = StubDetector(seed=3).detect(blank_frame())
    b = StubDetector(seed=3).detect(blank_frame())
    assert a == b and len(a) >= 20
    assert StubDetector.mode == "stub"
