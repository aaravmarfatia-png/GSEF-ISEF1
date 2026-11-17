"""One model per species (Spirulina + Chlorella), rotated-box (OBB) output, and datasets in models/."""

import json
import math
import os
import zipfile

import numpy as np
import pytest

from bioscan import service as svc
from bioscan.detector import (CONTAMINANT, TARGET, Detection, ModelError, MultiModelDetector, TFLiteDetector,
                              decode_output, model_classes, plan_models)
from bioscan.service import Service
from bioscan.settings import Settings
from fakes import FakeInterpreter, blank_frame


def fake_tflite(path, names, task="detect"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x1c\x00\x00\x00TFL3" + os.urandom(32))
    if names is not None:
        with zipfile.ZipFile(path, "a") as zf:
            zf.writestr("metadata.json", json.dumps({"task": task, "names": {str(k): v for k, v in names.items()}}))
    return path


def dataset(folder):
    (folder / "train" / "images").mkdir(parents=True)
    (folder / "train" / "labels").mkdir(parents=True)
    (folder / "data.yaml").write_text("train: train/images\nnames:\n  0: Spirulina\n")


def test_two_single_species_models_are_found_in_subfolders(tmp_path):
    s = fake_tflite(tmp_path / "Spirulina Detection" / "best_saved_model" / "best_int8.tflite", {0: "Spirulina"}, "obb")
    fake_tflite(tmp_path / "Spirulina Detection" / "best_saved_model" / "best_float32.tflite", {0: "Spirulina"}, "obb")
    c = fake_tflite(tmp_path / "chlorella.tflite", {0: "Chlorella vulgaris"})
    assert plan_models(str(tmp_path)) == [str(s), str(c)]


def test_a_dataset_is_recognised_as_not_a_model(tmp_path):
    dataset(tmp_path / "Spirulina Detection")
    with pytest.raises(ModelError, match="'Spirulina Detection' is a training dataset"):
        plan_models(str(tmp_path))


def test_one_species_alone_says_what_is_missing(tmp_path):
    fake_tflite(tmp_path / "spirulina_int8.tflite", {0: "Spirulina"})
    with pytest.raises(ModelError, match="no Chlorella model yet"):
        plan_models(str(tmp_path))
    os.remove(tmp_path / "spirulina_int8.tflite")
    fake_tflite(tmp_path / "c.tflite", {0: "Chlorella"})
    with pytest.raises(ModelError, match="no Spirulina model yet"):
        plan_models(str(tmp_path))


def test_one_two_species_model_still_works(tmp_path):
    both = fake_tflite(tmp_path / "best.tflite", {0: "Arthrospira", 1: "Chlorella"})
    assert plan_models(str(tmp_path)) == [str(both)]


def test_names_from_the_file_name_when_the_model_has_none(tmp_path):
    s = fake_tflite(tmp_path / "spirulina.tflite", None)
    c = fake_tflite(tmp_path / "Chlorella" / "model.tflite", None)
    assert plan_models(str(tmp_path)) == [str(s), str(c)]
    with pytest.raises(ModelError, match="put 'spirulina' or 'chlorella' in its file name"):
        model_classes(str(tmp_path / "model.tflite"), None, num_classes=1)


def test_explicit_paths_win(tmp_path):
    s = fake_tflite(tmp_path / "a.tflite", {0: "x"})
    c = fake_tflite(tmp_path / "b.tflite", {0: "y"})
    assert plan_models(str(tmp_path), str(s), str(c)) == [str(s), str(c)]
    with pytest.raises(ModelError, match="set both"):
        plan_models(str(tmp_path), str(s), "")


def test_obb_output_is_decoded_as_rotated_boxes():
    # [1, 4 + 1 class + angle, N]: one filament, long and tilted 30 degrees, normalised coordinates
    raw = np.array([[0.5, 0.5, 0.5, 0.05, 0.9, math.radians(30)]], np.float32).T[np.newaxis]
    (d,) = decode_output(raw, None, 320, 320, input_size=320, num_classes=1, layout="obb")
    assert d.class_id == 0 and d.polygon is not None and len(d.polygon) == 4
    xs = [p[0] for p in d.polygon]
    assert d.x1 == min(xs) and d.x2 == max(xs)
    # 160 px long at 30 degrees spans about 160*cos(30) = 139 px across
    assert 130 < d.x2 - d.x1 < 150


def test_rotated_overlap_removal_keeps_parallel_neighbours():
    # Two thin diagonal filaments side by side: upright boxes overlap a lot, rotated ones don't.
    a = [0.5, 0.50, 0.6, 0.03, 0.9, math.radians(45)]
    b = [0.5, 0.56, 0.6, 0.03, 0.8, math.radians(45)]
    raw = np.array([a, b], np.float32).T[np.newaxis]
    assert len(decode_output(raw, None, 320, 320, input_size=320, num_classes=1, layout="obb")) == 2


def test_obb_model_loads_with_its_task(tmp_path):
    path = fake_tflite(tmp_path / "spirulina.tflite", {0: "Spirulina"}, task="obb")
    out = np.array([[0.5, 0.5, 0.3, 0.05, 0.9, 0.2]], np.float32).T[np.newaxis]     # [1, 6, 1]
    det = TFLiteDetector(str(path), interpreter_factory=lambda p: FakeInterpreter(out, input_dtype=np.float32))
    assert det.layout == "obb" and det.species == {TARGET}
    (d,) = det.detect(blank_frame())
    assert d.class_id == TARGET and d.polygon is not None


class Fixed:
    def __init__(self, detections, path="x.tflite"):
        self.detections = detections
        self.path = path
        self.class_warning = None

    def detect(self, frame):
        return self.detections

    def describe(self):
        return self.path


def test_two_models_combine_counts():
    s = Fixed([Detection(0, 0, 50, 10, TARGET, 0.9), Detection(100, 100, 150, 110, TARGET, 0.8)])
    c = Fixed([Detection(200, 200, 210, 210, CONTAMINANT, 0.7)])
    found = MultiModelDetector([s, c]).detect(blank_frame())
    assert sorted(d.class_id for d in found) == [TARGET, TARGET, CONTAMINANT]


def test_one_model_failing_skips_the_whole_frame():
    s = Fixed([Detection(0, 0, 50, 10, TARGET, 0.9)])
    assert MultiModelDetector([s, Fixed(None)]).detect(blank_frame()) is None


def test_same_cell_claimed_by_both_models_counts_once():
    cell = (100, 100, 120, 120)
    s = Fixed([Detection(*cell, TARGET, 0.55)])
    c = Fixed([Detection(101, 99, 121, 119, CONTAMINANT, 0.85)])
    multi = MultiModelDetector([s, c], cross_iou=0.5)
    (d,) = multi.detect(blank_frame())
    assert d.class_id == CONTAMINANT and multi.conflicts == 1
    # A small Chlorella cell lying on a long filament is a different cell: both kept.
    s2 = Fixed([Detection(0, 100, 300, 120, TARGET, 0.9)])
    assert len(MultiModelDetector([s2, c]).detect(blank_frame())) == 2


def test_service_loads_both_models(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "MODEL_SETTLE_S", 0)
    models = tmp_path / "models"
    dataset(models / "Spirulina Detection")
    s_out = np.array([[0.5, 0.5, 0.3, 0.05, 0.9, 0.2]], np.float32).T[np.newaxis]
    c_out = np.array([[0.2, 0.2, 0.02, 0.02, 0.8]], np.float32).T[np.newaxis]

    settings = Settings(data_dir=str(tmp_path / "data"), model_path=str(models))
    service = Service(settings, start_display=False)

    def make(path):
        out = s_out if "pirulina" in path else c_out
        return TFLiteDetector(path, interpreter_factory=lambda p: FakeInterpreter(out, input_dtype=np.float32))

    monkeypatch.setattr(svc, "TFLiteDetector", lambda path, conf_threshold: make(path))
    assert not service.ensure_detector()
    assert "training dataset" in service.state.snapshot()["problems"]["model"]

    fake_tflite(models / "Spirulina Detection" / "best_int8.tflite", {0: "Spirulina"}, "obb")
    assert not service.ensure_detector()
    assert "no Chlorella model yet" in service.state.snapshot()["problems"]["model"]

    fake_tflite(models / "Chlorella Detection" / "best_int8.tflite", {0: "Chlorella"})
    assert service.ensure_detector()
    assert isinstance(service.detector, MultiModelDetector)
    found = service.detector.detect(blank_frame())
    assert sorted(d.class_id for d in found) == [TARGET, CONTAMINANT]
