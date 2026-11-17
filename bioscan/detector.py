"""Runs the TFLite model(s) and turns their output into cell detections.

Drop exported models into models/ (any file name, in subfolders too). Either
one model that detects both species, or two single-species models: one for
Arthrospira (Spirulina) and one for Chlorella. Each model's class names, which
Ultralytics stores inside the .tflite file, say which species it detects. For
a file without names, a folder or file name containing "spirulina" or
"chlorella" is used instead.

Output layouts read (C = number of classes):

  YOLOv8 / YOLO11:          [1, 4 + C, N]      cx, cy, w, h, class scores
  YOLOv8-OBB (rotated):     [1, 4 + C + 1, N]  cx, cy, w, h, class scores, angle
  YOLOv5:                   [1, N, 5 + C]      cx, cy, w, h, objectness, class scores
  end-to-end (NMS inside):  [1, N, 6]          x1, y1, x2, y2, score, class

Check models with `python -m bioscan.check_model`.
"""

import ast
import json
import logging
import math
import os
import random
import zipfile
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from . import config

log = logging.getLogger(__name__)

OTHER_CLASS_ID = -1     # a class that is neither species (e.g. debris), not counted
TARGET = config.TARGET_CLASS_ID
CONTAMINANT = config.CONTAMINANT_CLASS_ID

TARGET_WORDS = ("arthrospira", "spirulina", "platensis")
CONTAMINANT_WORDS = ("chlorella", "vulgaris")
SPECIES_NAMES = {TARGET: "Arthrospira", CONTAMINANT: "Chlorella"}

LETTERBOX_GRAY = 114    # the padding colour Ultralytics trains and predicts with
SKIP_DIRS = {"images", "labels", "train", "valid", "val", "test", "__pycache__"}


class ModelError(RuntimeError):
    """A model file is missing, unreadable, or not one this scanner can use."""


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    confidence: float
    polygon: Optional[tuple] = None     # 4 corner points for a rotated box


def read_metadata(path):
    """Return the metadata Ultralytics appends to its .tflite files, or {} if there is none."""
    try:
        with zipfile.ZipFile(path) as zf:
            raw = zf.read(zf.namelist()[0]).decode("utf-8")
    except (OSError, zipfile.BadZipFile, IndexError, KeyError):
        return {}
    try:
        meta = json.loads(raw)
    except ValueError:
        try:
            meta = ast.literal_eval(raw)    # older exports wrote a Python dict
        except (ValueError, SyntaxError):
            return {}
    if not isinstance(meta, dict):
        return {}
    names = meta.get("names")
    if isinstance(names, dict):
        meta["names"] = {int(k): str(v) for k, v in names.items()}
    elif isinstance(names, list):
        meta["names"] = dict(enumerate(map(str, names)))
    return meta


def species_of(text):
    lower = text.lower()
    if any(w in lower for w in TARGET_WORDS):
        return TARGET
    if any(w in lower for w in CONTAMINANT_WORDS):
        return CONTAMINANT
    return OTHER_CLASS_ID


def class_mapping(names):
    """Map a two-species model's class ids to ours. Returns (mapping, warning or None).

    Raises ModelError if the class names don't include both species.
    """
    if not names:
        return ({0: TARGET, 1: CONTAMINANT},
                "the model file has no class names, so class 0 is assumed to be Arthrospira "
                "and class 1 Chlorella")
    mapping = {i: species_of(n) for i, n in names.items()}
    if TARGET not in mapping.values() or CONTAMINANT not in mapping.values():
        listed = ", ".join(f"{i}={n}" for i, n in sorted(names.items())[:10])
        raise ModelError(f"the model's classes ({listed}) need one named Arthrospira (or Spirulina) "
                         "and one named Chlorella")
    return mapping, _other_warning(names, mapping)


def _other_warning(names, mapping):
    others = [n for i, n in names.items() if mapping[i] == OTHER_CLASS_ID]
    return f"classes not counted: {', '.join(others)}" if others else None


def model_classes(path, names, num_classes=None):
    """Work out which species a model detects.

    Returns (mapping, species covered, warning or None). Uses the class names
    in the file, or for a file without names, the file and folder names.
    """
    if names:
        mapping = {i: species_of(n) for i, n in names.items()}
        covered = {s for s in mapping.values() if s != OTHER_CLASS_ID}
        if not covered:
            listed = ", ".join(f"{i}={n}" for i, n in sorted(names.items())[:10])
            raise ModelError(f"{os.path.basename(path)}: the model's classes ({listed}) need to include "
                             "Arthrospira (or Spirulina) and/or Chlorella")
        return mapping, covered, _other_warning(names, mapping)
    guess = species_of(path)
    if num_classes == 1 or (num_classes is None and guess != OTHER_CLASS_ID):
        if guess == OTHER_CLASS_ID:
            raise ModelError(f"{os.path.basename(path)} has one class and no class names; put "
                             "'spirulina' or 'chlorella' in its file name so the scanner knows which it is")
        return ({0: guess}, {guess},
                f"no class names in the file; going by its name, it detects {SPECIES_NAMES[guess]}")
    mapping, warning = class_mapping(None)
    return mapping, {TARGET, CONTAMINANT}, warning


def output_layout(shape, num_classes, end2end=False, task="detect"):
    """Work out the output layout from the tensor shape. Raises ModelError if it's unusable."""
    dims = [int(d) for d in shape]
    if len(dims) == 3 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) != 2:
        raise ModelError(f"the model's output shape {list(shape)} isn't a YOLO detection output")
    rows, cols = dims
    if task == "obb":
        if end2end:
            raise ModelError("end-to-end rotated-box (OBB) models aren't supported; export without NMS")
        channels = 4 + num_classes + 1
        if rows == channels and cols != rows:
            return "obb"
        if cols == channels:
            return "obb_transposed"
        raise ModelError(f"a rotated-box model with {num_classes} classes should give [1, {channels}, N], "
                         f"got {list(shape)}")
    if end2end:
        if cols == 6:
            return "end2end"
        raise ModelError(f"end-to-end output should be [1, N, 6], got {list(shape)}")
    if rows == 4 + num_classes and cols != rows:
        return "yolov8"
    if cols == 5 + num_classes:
        return "yolov5"
    if cols == 4 + num_classes:
        return "yolov8_transposed"
    raise ModelError(
        f"the model's output shape {list(shape)} doesn't fit {num_classes} classes "
        f"(a YOLOv8 model would give [1, {4 + num_classes}, N]); is this the right model?")


def _channels(layout, num_classes):
    return {"yolov8": 4 + num_classes, "yolov8_transposed": 4 + num_classes, "yolov5": 5 + num_classes,
            "end2end": 6, "obb": 5 + num_classes, "obb_transposed": 5 + num_classes}[layout]


def _rows_for(values, layout, num_classes):
    arr = values[0] if values.ndim == 3 and values.shape[0] == 1 else values
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D or [1, ...] output tensor, got shape {values.shape}")
    channels = _channels(layout, num_classes)
    channels_first = layout in ("yolov8", "obb")
    if (arr.shape[0] if channels_first else arr.shape[1]) != channels:
        raise ValueError(f"output shape {values.shape} doesn't match the {layout} layout")
    return arr.T if channels_first else arr


def _auto_layout(values, num_classes):
    if values.ndim == 3 and values.shape[0] != 1:
        raise ValueError(f"expected batch size 1, got shape {values.shape}")
    arr = values[0] if values.ndim == 3 else values
    try:
        return output_layout(arr.shape, num_classes)
    except ModelError as exc:
        raise ValueError(str(exc)) from None


def decode_output(raw, out_quant, orig_w, orig_h,
                  input_size=config.INPUT_SIZE,
                  num_classes=config.NUM_CLASSES,
                  conf_threshold=config.CONF_THRESHOLD,
                  iou_threshold=config.NMS_IOU_THRESHOLD,
                  layout=None, letterbox=None):
    """Decode a raw YOLO output tensor into detections in frame pixels.

    out_quant is the output's (scale, zero_point), or None for float output.
    layout is one of output_layout()'s results, or None to work it out from
    the shape. letterbox is (scale, pad_x, pad_y) when the frame was
    letterboxed into the model input; otherwise it was stretched.
    Raises ValueError for a tensor that doesn't fit.
    """
    values = np.asarray(raw).astype(np.float32)
    # TFLite reports a scale of 0 for tensors that aren't quantized.
    if out_quant is not None and out_quant[0] != 0:
        scale, zero_point = out_quant
        values = (values - float(zero_point)) * float(scale)

    layout = layout or _auto_layout(values, num_classes)
    rows = _rows_for(values, layout, num_classes)
    if rows.shape[0] == 0:
        return []

    angle = None
    if layout == "end2end":
        confidence = rows[:, 4]
        best_class = rows[:, 5].astype(int)
        x1, y1, x2, y2 = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)
    else:
        boxes = rows[:, 0:4]
        if layout == "yolov5":
            class_scores = rows[:, 5:]
        elif layout in ("obb", "obb_transposed"):
            class_scores = rows[:, 4:4 + num_classes]
            angle = rows[:, 4 + num_classes]
        else:
            class_scores = rows[:, 4:]
        best_class = np.argmax(class_scores, axis=1)
        confidence = class_scores[np.arange(len(rows)), best_class]
        if layout == "yolov5":
            confidence = confidence * rows[:, 4]

    keep = confidence >= conf_threshold
    if not np.any(keep):
        return []
    boxes, confidence, best_class = boxes[keep], confidence[keep], best_class[keep]
    if angle is not None:
        angle = angle[keep]

    # Ultralytics TFLite exports give boxes as fractions of the input size.
    if float(np.max(np.abs(boxes))) <= 1.5:
        boxes = boxes * float(input_size)

    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    if letterbox is not None:
        scale, pad_x, pad_y = letterbox
        cx, cy, bw, bh = (cx - pad_x) / scale, (cy - pad_y) / scale, bw / scale, bh / scale
    else:
        sx, sy = orig_w / float(input_size), orig_h / float(input_size)
        cx, cy, bw, bh = cx * sx, cy * sy, bw * sx, bh * sy

    if angle is not None:
        return _rotated_detections(cx, cy, bw, bh, angle, confidence, best_class,
                                   orig_w, orig_h, conf_threshold, iou_threshold)

    x1 = np.clip(cx - bw / 2, 0, orig_w)
    y1 = np.clip(cy - bh / 2, 0, orig_h)
    x2 = np.clip(cx + bw / 2, 0, orig_w)
    y2 = np.clip(cy + bh / 2, 0, orig_h)

    if layout == "end2end":
        kept = np.arange(len(confidence))     # the model already removed overlaps
    else:
        nms_boxes = [[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
                     for i in range(len(confidence))]
        kept = cv2.dnn.NMSBoxes(nms_boxes, confidence.tolist(), float(conf_threshold), float(iou_threshold))

    detections = []
    for i in np.asarray(kept, dtype=int).reshape(-1):
        bx1, by1, bx2, by2 = (int(round(float(v[i]))) for v in (x1, y1, x2, y2))
        if bx2 <= bx1 or by2 <= by1:
            continue    # box collapsed to nothing after clamping to the frame
        detections.append(Detection(bx1, by1, bx2, by2, int(best_class[i]), float(confidence[i])))
    return detections


def _rotated_detections(cx, cy, bw, bh, angle, confidence, best_class, w, h, conf_threshold, iou_threshold):
    # Rotated boxes need rotated overlap removal; long diagonal filaments would
    # otherwise suppress neighbours whose upright boxes overlap but cells don't.
    rects = [((float(cx[i]), float(cy[i])), (float(bw[i]), float(bh[i])), math.degrees(float(angle[i])))
             for i in range(len(confidence))]
    kept = cv2.dnn.NMSBoxesRotated(rects, confidence.tolist(), float(conf_threshold), float(iou_threshold))
    detections = []
    for i in np.asarray(kept, dtype=int).reshape(-1):
        corners = cv2.boxPoints(rects[i])
        xs = np.clip(corners[:, 0], 0, w)
        ys = np.clip(corners[:, 1], 0, h)
        bx1, by1, bx2, by2 = (int(round(float(v))) for v in (xs.min(), ys.min(), xs.max(), ys.max()))
        if bx2 <= bx1 or by2 <= by1:
            continue
        polygon = tuple((int(round(float(x))), int(round(float(y)))) for x, y in corners)
        detections.append(Detection(bx1, by1, bx2, by2, int(best_class[i]), float(confidence[i]), polygon))
    return detections


def load_interpreter(model_path):
    for module_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            module = __import__(module_name, fromlist=["Interpreter"])
            return module.Interpreter(model_path=model_path, num_threads=4)
        except ImportError:
            pass
    try:
        import tensorflow as tf
    except ImportError:
        raise ImportError("No TFLite runtime found. Install one with `pip install ai-edge-litert`.") from None
    return tf.lite.Interpreter(model_path=model_path, num_threads=4)


def _prefer_int8(paths):
    """Of several exports of the same model, the 8-bit one."""
    if len(paths) == 1:
        return paths[0]
    int8 = [p for p in paths if "int8" in os.path.basename(p).lower()
            or "integer_quant" in os.path.basename(p).lower()]
    return int8[0] if len(int8) == 1 else None


def find_model(configured_path):
    """Return the single model file to use (one model that detects both species).

    Uses `configured_path` if it exists. Otherwise looks in its folder for a
    single .tflite file, so a model can be dropped in under any name.
    """
    if os.path.isfile(configured_path):
        return configured_path
    folder = os.path.dirname(configured_path) or "."
    try:
        files = sorted(os.listdir(folder))
    except OSError:
        raise ModelError(f"model folder {folder} doesn't exist") from None
    tflite = [os.path.join(folder, f) for f in files if f.lower().endswith(".tflite")]
    if tflite:
        chosen = _prefer_int8(tflite)
        if chosen:
            return chosen
        raise ModelError(f"several models in {folder} ({', '.join(map(os.path.basename, tflite))}); "
                         "keep one, or set model.path in the settings")
    _explain_missing(folder, [os.path.join(folder, f) for f in files], configured_path)


def _walk(folder, max_depth=4):
    """Files under `folder`, skipping training-image folders (a dataset can have thousands)."""
    base_depth = folder.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith("."))
        if root.count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
        for name in sorted(files):
            yield os.path.join(root, name)


def _explain_missing(folder, files, configured_path=None):
    weights = [f for f in files if f.lower().endswith((".pt", ".onnx", ".h5", ".keras"))]
    if weights:
        name = os.path.relpath(weights[0], folder)
        raise ModelError(f"{name} isn't a .tflite file. Convert it on Google Colab or Linux with "
                         f"`python tools/export_model.py \"{name}\" --data data.yaml`, "
                         "then put the .tflite file in models/")
    datasets = [f for f in files if os.path.basename(f) == "data.yaml"]
    if datasets:
        name = os.path.relpath(os.path.dirname(datasets[0]), folder)
        raise ModelError(f"'{name}' is a training dataset (images and labels), not a trained model. "
                         "Train it with tools/train_model.py, then put the .tflite file in models/")
    where = f"nothing at {configured_path}; " if configured_path else ""
    raise ModelError(f"no model yet: {where}put the .tflite file in {folder}")


def plan_models(model_path, spirulina_path="", chlorella_path=""):
    """Decide which model file(s) to load. Returns a list of paths: one combined model, or two.

    With spirulina_path and chlorella_path set, those are used. Otherwise
    `model_path` is a file, or a folder searched for .tflite files.
    Raises ModelError explaining what's missing or ambiguous.
    """
    if spirulina_path or chlorella_path:
        if not (spirulina_path and chlorella_path):
            raise ModelError("set both model.spirulina_path and model.chlorella_path, or neither")
        for p in (spirulina_path, chlorella_path):
            if not os.path.isfile(p):
                raise ModelError(f"model file {p} not found")
        return [spirulina_path, chlorella_path]
    if os.path.isfile(model_path):
        return [model_path]
    folder = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
    if not os.path.isdir(folder):
        raise ModelError(f"model folder {folder} doesn't exist")
    files = list(_walk(folder))
    tflite = [f for f in files if f.lower().endswith(".tflite")]
    if not tflite:
        _explain_missing(folder, files, None if os.path.isdir(model_path) else model_path)

    by_species = {TARGET: [], CONTAMINANT: [], "both": []}
    for path in tflite:
        try:
            _, covered, _ = model_classes(path, read_metadata(path).get("names"))
        except ModelError:
            continue
        key = "both" if covered == {TARGET, CONTAMINANT} else covered.pop()
        by_species[key].append(path)

    def pick(paths, what):
        chosen = _prefer_int8(paths)
        if chosen is None:
            listed = ", ".join(os.path.relpath(p, folder) for p in paths)
            raise ModelError(f"several {what} models ({listed}); keep one, or set "
                             "model.spirulina_path / model.chlorella_path in the settings")
        return chosen

    single = by_species[TARGET] or by_species[CONTAMINANT]
    if single:
        if not by_species[TARGET]:
            raise ModelError(f"found a Chlorella model ({os.path.relpath(by_species[CONTAMINANT][0], folder)}) "
                             "but no Spirulina model yet; add it to models/")
        if not by_species[CONTAMINANT]:
            raise ModelError(f"found a Spirulina model ({os.path.relpath(by_species[TARGET][0], folder)}) "
                             "but no Chlorella model yet; add it to models/")
        return [pick(by_species[TARGET], "Spirulina"), pick(by_species[CONTAMINANT], "Chlorella")]
    if by_species["both"]:
        return [pick(by_species["both"], "two-species")]
    listed = ", ".join(os.path.relpath(p, folder) for p in tflite)
    raise ModelError(f"can't tell what {listed} detects: its classes aren't named Spirulina/Arthrospira "
                     "or Chlorella, and neither is the file")


class TFLiteDetector:
    mode = "model"

    def __init__(self, model_path=config.MODEL_PATH, interpreter_factory=load_interpreter,
                 conf_threshold=config.CONF_THRESHOLD, iou_threshold=config.NMS_IOU_THRESHOLD,
                 letterbox=True):
        self.path = model_path
        self.metadata = read_metadata(model_path)
        names = self.metadata.get("names")
        task = self.metadata.get("task", "detect")
        try:
            self.interpreter = interpreter_factory(model_path)
            self.interpreter.allocate_tensors()
        except (ValueError, RuntimeError) as exc:
            raise ModelError(f"{os.path.basename(model_path)} couldn't be loaded as a TFLite model: {exc}") from None
        self._input = self.interpreter.get_input_details()[0]
        self._output = self.interpreter.get_output_details()[0]
        shape = self._input["shape"]
        if len(shape) != 4 or int(shape[3]) != 3:
            raise ModelError(f"the model expects input {list(shape)}; it should be [1, H, W, 3]")
        self.input_h, self.input_w = int(shape[1]), int(shape[2])
        num_classes = len(names) if names else self._classes_from_shape(task)
        self.class_map, self.species, self.class_warning = model_classes(model_path, names, num_classes)
        self.num_classes = num_classes
        self.layout = output_layout(self._output["shape"], num_classes, bool(self.metadata.get("end2end")), task)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.letterbox = letterbox
        self._letterbox_params = None

    def _classes_from_shape(self, task):
        dims = sorted(int(d) for d in self._output["shape"] if int(d) != 1)
        if len(dims) == 2:
            extra = 5 if task == "obb" else 4
            if dims[0] - extra in (1, 2):
                return dims[0] - extra
        return config.NUM_CLASSES

    @property
    def mtime(self):
        try:
            return os.path.getmtime(self.path)
        except OSError:
            return None

    def describe(self):
        names = self.metadata.get("names") or {}
        labels = {**SPECIES_NAMES, OTHER_CLASS_ID: "not counted"}
        classes = ", ".join(f"{names.get(i, i)}->{labels[c]}" for i, c in sorted(self.class_map.items()))
        quant = "8-bit" if np.issubdtype(self._input["dtype"], np.integer) or self._is_quantized() else "float"
        return (f"{os.path.basename(self.path)}: {self.layout}, input {self.input_w}x{self.input_h}, "
                f"{quant}, classes {classes}")

    def _is_quantized(self):
        try:
            details = self.interpreter.get_tensor_details()
        except (AttributeError, RuntimeError, ValueError):
            return False
        return any(np.issubdtype(d["dtype"], np.integer) and d.get("quantization", (0, 0))[0]
                   for d in details)

    def preprocess(self, frame):
        h, w = frame.shape[:2]
        if self.letterbox:
            # Shrink to fit and pad with gray, keeping the cells' shape (as Ultralytics does).
            scale = min(self.input_w / w, self.input_h / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            pad_x, pad_y = (self.input_w - nw) // 2, (self.input_h - nh) // 2
            canvas = np.full((self.input_h, self.input_w, 3), LETTERBOX_GRAY, dtype=np.uint8)
            canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            self._letterbox_params = (scale, pad_x, pad_y)
            resized = canvas
        else:
            resized = cv2.resize(frame, (self.input_w, self.input_h))
        x = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        dtype = self._input["dtype"]
        if np.issubdtype(dtype, np.integer):
            scale, zero_point = self._input.get("quantization", (0.0, 0))
            x = np.round(x / scale + zero_point) if scale else np.round(x * 255.0)
            info = np.iinfo(dtype)
            x = np.clip(x, info.min, info.max)
        return x.astype(dtype)[np.newaxis, ...]

    def detect(self, frame):
        self.interpreter.set_tensor(self._input["index"], self.preprocess(frame))
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self._output["index"])
        h, w = frame.shape[:2]
        try:
            found = decode_output(raw, self._output.get("quantization"), w, h,
                                  input_size=self.input_w, num_classes=self.num_classes,
                                  conf_threshold=self.conf_threshold, iou_threshold=self.iou_threshold,
                                  layout=self.layout,
                                  letterbox=self._letterbox_params if self.letterbox else None)
        except (ValueError, IndexError, TypeError, cv2.error) as exc:
            # One bad output tensor shouldn't stop a scan. Returning None tells
            # the scanner to leave this frame out of the counts.
            log.error("Skipping frame: couldn't decode output of %s (%s)", os.path.basename(self.path), exc)
            return None
        return [Detection(d.x1, d.y1, d.x2, d.y2, self.class_map.get(d.class_id, OTHER_CLASS_ID),
                          d.confidence, d.polygon)
                for d in found]


def _iou(a, b):
    ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


class MultiModelDetector:
    """Runs a Spirulina model and a Chlorella model on each frame and combines the cells.

    If either model fails on a frame, the whole frame is skipped: counting only
    one species would make the contamination look higher or lower than it is.
    When the two models claim the same cell (boxes overlapping more than
    `cross_iou`), only the more confident answer is kept.
    """

    mode = "model"

    def __init__(self, detectors, cross_iou=0.5):
        self.detectors = detectors
        self.cross_iou = cross_iou
        self.conflicts = 0

    @property
    def path(self):
        return self.detectors[0].path

    @property
    def class_warning(self):
        warnings = [d.class_warning for d in self.detectors if getattr(d, "class_warning", None)]
        return "; ".join(warnings) or None

    def describe(self):
        return " + ".join(d.describe() for d in self.detectors)

    def detect(self, frame):
        found = []
        for detector in self.detectors:
            result = detector.detect(frame)
            if result is None:
                return None
            found.extend(d for d in result if d.class_id != OTHER_CLASS_ID)
        if self.cross_iou >= 1:
            return found
        found.sort(key=lambda d: d.confidence, reverse=True)
        kept = []
        for d in found:
            clash = next((k for k in kept if k.class_id != d.class_id and _iou(k, d) > self.cross_iou), None)
            if clash is None:
                kept.append(d)
            else:
                self.conflicts += 1
        return kept


class StubDetector:
    """Makes up repeatable detections so the system can be demoed without a model.

    The display shows "STUB MODEL" while this is in use.
    """

    mode = "stub"
    path = None

    def __init__(self, contaminant_fraction=0.02, cells_per_frame=(20, 40), seed=7):
        self.contaminant_fraction = contaminant_fraction
        self.cells_per_frame = cells_per_frame
        self._rng = random.Random(seed)

    def describe(self):
        return "stub detections (demo only)"

    def detect(self, frame):
        h, w = frame.shape[:2]
        rng = self._rng
        detections = []
        for _ in range(rng.randint(*self.cells_per_frame)):
            if rng.random() < self.contaminant_fraction:
                class_id = CONTAMINANT
            else:
                class_id = TARGET
            bw, bh = rng.randint(12, 40), rng.randint(12, 40)
            x, y = rng.randint(0, max(0, w - bw - 1)), rng.randint(0, max(0, h - bh - 1))
            detections.append(Detection(x, y, x + bw, y + bh, class_id, round(rng.uniform(0.6, 0.99), 3)))
        return detections


def annotate(frame, detections):
    img = frame.copy()
    for d in detections:
        color = config.CLASS_COLORS_BGR.get(d.class_id, (200, 200, 200))
        if d.polygon:
            cv2.polylines(img, [np.array(d.polygon, np.int32)], True, color, 2)
        else:
            cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), color, 2)
    return img
