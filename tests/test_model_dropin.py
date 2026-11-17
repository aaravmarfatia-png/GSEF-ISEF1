"""Dropping a YOLOv8 .tflite file into models/: finding it, reading its classes, decoding it."""

import importlib.util
import json
import os
import pathlib
import time
import zipfile

import numpy as np
import pytest

from bioscan import detector as det
from bioscan import service as svc
from bioscan.detector import (OTHER_CLASS_ID, ModelError, TFLiteDetector, class_mapping, decode_output,
                              find_model, output_layout, read_metadata)
from bioscan.service import Service
from bioscan.settings import Settings
from fakes import FakeInterpreter, blank_frame

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAMES = {0: "Arthrospira platensis", 1: "Chlorella vulgaris"}


def fake_tflite(path, names=NAMES, end2end=False, extra=None):
    """A stand-in .tflite: flatbuffer-ish bytes plus metadata appended the way Ultralytics does it."""
    path.write_bytes(b"\x1c\x00\x00\x00TFL3" + os.urandom(64))
    if names is not None:
        meta = {"author": "Ultralytics", "task": "detect", "imgsz": [320, 320], "end2end": end2end,
                "names": {str(k): v for k, v in names.items()}, **(extra or {})}
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("metadata.json", json.dumps(meta))
    return path


def v8_output(preds, n_classes=2):
    """preds: (cx, cy, w, h, *scores) normalised like an Ultralytics INT8 export -> [1, 4+C, N]."""
    arr = np.array(preds, dtype=np.float32).T[np.newaxis, ...]
    assert arr.shape[1] == 4 + n_classes
    return arr


def test_reads_ultralytics_metadata(tmp_path):
    meta = read_metadata(fake_tflite(tmp_path / "best_int8.tflite"))
    assert meta["names"] == NAMES and meta["task"] == "detect"
    assert read_metadata(fake_tflite(tmp_path / "plain.tflite", names=None)) == {}


def test_reads_older_python_dict_metadata(tmp_path):
    path = tmp_path / "old.tflite"
    path.write_bytes(b"TFL3")
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr("metadata.json", str({"names": {0: "spirulina", 1: "chlorella"}}))
    assert read_metadata(path)["names"] == {0: "spirulina", 1: "chlorella"}


def test_class_order_comes_from_the_names():
    assert class_mapping(NAMES)[0] == {0: 0, 1: 1}
    reversed_map, warning = class_mapping({0: "Chlorella", 1: "Spirulina"})
    assert reversed_map == {0: 1, 1: 0} and warning is None
    with_debris, warning = class_mapping({0: "arthrospira", 1: "debris", 2: "chlorella"})
    assert with_debris[1] == OTHER_CLASS_ID and "debris" in warning


def test_wrong_model_is_refused():
    with pytest.raises(ModelError, match="Arthrospira"):
        class_mapping({0: "person", 1: "bicycle", 2: "car"})


def test_no_names_assumes_default_order_with_warning():
    mapping, warning = class_mapping(None)
    assert mapping == {0: 0, 1: 1} and "assumed" in warning


def test_output_layouts():
    assert output_layout([1, 6, 2100], 2) == "yolov8"
    assert output_layout([1, 2100, 7], 2) == "yolov5"
    assert output_layout([1, 300, 6], 2, end2end=True) == "end2end"
    with pytest.raises(ModelError, match="doesn't fit 2 classes"):
        output_layout([1, 84, 8400], 2)                 # an 80-class COCO model


def test_find_model_by_any_name(tmp_path):
    configured = str(tmp_path / "model.tflite")
    with pytest.raises(ModelError, match="no model yet"):
        find_model(configured)
    (tmp_path / "best.pt").write_bytes(b"x")
    with pytest.raises(ModelError, match="export_model.py best.pt"):
        find_model(configured)
    fake_tflite(tmp_path / "best_float32.tflite")
    assert find_model(configured).endswith("best_float32.tflite")
    fake_tflite(tmp_path / "best_int8.tflite")
    assert find_model(configured).endswith("best_int8.tflite")   # the 8-bit one wins
    fake_tflite(tmp_path / "other.tflite")
    assert find_model(configured).endswith("best_int8.tflite")   # still the only 8-bit one
    two = tmp_path / "two"
    two.mkdir()
    fake_tflite(two / "a.tflite")
    fake_tflite(two / "b.tflite")
    with pytest.raises(ModelError, match="several models"):
        find_model(str(two / "model.tflite"))
    fake_tflite(tmp_path / "model.tflite")
    assert find_model(configured) == configured                  # an exact name always wins


def test_reversed_classes_are_counted_correctly(tmp_path):
    path = fake_tflite(tmp_path / "best_int8.tflite", names={0: "Chlorella vulgaris", 1: "Arthrospira platensis"})
    out = v8_output([(0.5, 0.5, 0.1, 0.1, 0.0, 0.9),     # model class 1 = Arthrospira
                     (0.2, 0.2, 0.05, 0.05, 0.8, 0.0)])  # model class 0 = Chlorella
    detector = TFLiteDetector(str(path), interpreter_factory=lambda p: FakeInterpreter(out, input_dtype=np.float32))
    assert detector.class_warning is None
    found = sorted(d.class_id for d in detector.detect(blank_frame()))
    assert found == [0, 1]
    by_conf = {round(d.confidence, 1): d.class_id for d in detector.detect(blank_frame())}
    assert by_conf[0.9] == 0 and by_conf[0.8] == 1               # mapped to our ids


def test_letterbox_maps_boxes_back_to_the_frame(tmp_path):
    path = fake_tflite(tmp_path / "m.tflite")
    # 640x480 frame into a 320x320 input: scale 0.5, 40 px gray bars top and bottom.
    # A box centred at input (160, 60) is at frame (320, (60-40)/0.5 = 40).
    out = v8_output([(0.5, 60 / 320, 20 / 320, 20 / 320, 0.95, 0.0)])
    interp = FakeInterpreter(out, input_dtype=np.float32)
    detector = TFLiteDetector(str(path), interpreter_factory=lambda p: interp)
    (d,) = detector.detect(blank_frame(640, 480, value=255))
    assert (d.x1, d.y1, d.x2, d.y2) == (300, 20, 340, 60)
    padded = interp.last_input[0]
    assert padded[0, 160, 0] == pytest.approx(114 / 255)          # gray bar at the top
    assert padded[160, 160, 0] == pytest.approx(1.0)              # the white frame in the middle


def test_end2end_output(tmp_path):
    path = fake_tflite(tmp_path / "e2e.tflite", end2end=True)
    rows = np.zeros((1, 300, 6), np.float32)
    rows[0, 0] = [100, 140, 140, 180, 0.9, 1]                     # x1 y1 x2 y2 score class (input px)
    detector = TFLiteDetector(str(path), interpreter_factory=lambda p: FakeInterpreter(rows, input_dtype=np.float32),
                              letterbox=False)
    (d,) = detector.detect(blank_frame(320, 320))
    assert (d.x1, d.y1, d.x2, d.y2, d.class_id) == (100, 140, 140, 180, 1)


def test_loading_a_coco_model_fails_with_a_clear_message(tmp_path):
    names = {i: f"class{i}" for i in range(80)}
    names[0] = "person"
    path = fake_tflite(tmp_path / "yolov8n.tflite", names=names)
    with pytest.raises(ModelError, match="Arthrospira"):
        TFLiteDetector(str(path), interpreter_factory=lambda p: FakeInterpreter(np.zeros((1, 84, 2100), np.float32)))


def test_decode_still_auto_detects_without_a_layout():
    raw = v8_output([(0.5, 0.5, 0.1, 0.1, 0.9, 0.0)])
    (d,) = decode_output(raw, None, 320, 320, input_size=320)
    assert d.class_id == 0


def test_service_picks_up_a_model_dropped_in_while_running(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "MODEL_SETTLE_S", 0)
    models = tmp_path / "models"
    models.mkdir()
    out = v8_output([(0.5, 0.5, 0.1, 0.1, 0.9, 0.0)])
    loads = []

    def factory():
        path = find_model(str(models / "model.tflite"))
        if path.endswith("broken.tflite"):
            raise ModelError("broken.tflite couldn't be loaded as a TFLite model")
        loads.append(path)
        return TFLiteDetector(path, interpreter_factory=lambda p: FakeInterpreter(out, input_dtype=np.float32))

    s = Settings(data_dir=str(tmp_path / "data"), model_path=str(models / "model.tflite"))
    service = Service(s, start_display=False, detector_factory=factory)

    assert not service.ensure_detector()
    assert "no model yet" in service.state.snapshot()["problems"]["model"]

    fake_tflite(models / "best_int8.tflite")                       # drag and drop
    assert service.ensure_detector() and loads == [str(models / "best_int8.tflite")]
    assert "model" not in service.state.snapshot()["problems"]
    first = service.detector

    fake_tflite(models / "best_int8.tflite")                       # replaced with a new version that
    older = time.time() - 3600                                      # kept the original file's older time
    os.utime(models / "best_int8.tflite", (older, older))
    assert service.ensure_detector() and service.detector is not first and len(loads) == 2

    os.remove(models / "best_int8.tflite")
    fake_tflite(models / "broken.tflite")                          # a bad file doesn't take the old one away
    assert service.ensure_detector() and service.detector is not None
    assert "still using the previous one" in service.state.snapshot()["problems"]["model"]


def test_export_script_checks_class_names():
    spec = importlib.util.spec_from_file_location("export_model", ROOT / "tools" / "export_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.check_names({0: "Arthrospira platensis", 1: "Chlorella vulgaris"})
    assert not module.check_names({0: "person", 1: "car"})
