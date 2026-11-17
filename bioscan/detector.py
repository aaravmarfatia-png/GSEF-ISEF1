"""Runs the TFLite model and turns its output into cell detections.

Drop the exported model into models/ (any name ending in .tflite). It is made
for Ultralytics YOLOv8 exports, and also reads these output layouts:

  YOLOv8 / YOLO11:          [1, 4 + C, N]   cx, cy, w, h, class scores
  YOLOv5:                   [1, N, 5 + C]   cx, cy, w, h, objectness, class scores
  end-to-end (NMS inside):  [1, N, 6]       x1, y1, x2, y2, score, class

Ultralytics stores the class names inside the .tflite file. They are used to
find which class is Arthrospira and which is Chlorella, so the order the
classes were trained in doesn't matter.

Check a model with `python -m bioscan.check_model`.
"""

import ast
import json
import logging
import os
import random
import zipfile
from dataclasses import dataclass

import cv2
import numpy as np

from . import config

log = logging.getLogger(__name__)

OTHER_CLASS_ID = -1     # a class that is neither species (e.g. debris), not counted

TARGET_WORDS = ("arthrospira", "spirulina", "platensis")
CONTAMINANT_WORDS = ("chlorella", "vulgaris")

LETTERBOX_GRAY = 114    # the padding colour Ultralytics trains and predicts with


class ModelError(RuntimeError):
    """The model file is missing, unreadable, or not a model this scanner can use."""


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    confidence: float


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


def class_mapping(names):
    """Map the model's class ids to ours. Returns (mapping, warning or None).

    Raises ModelError if the class names don't include both species.
    """
    if not names:
        return ({0: config.TARGET_CLASS_ID, 1: config.CONTAMINANT_CLASS_ID},
                "the model file has no class names, so class 0 is assumed to be Arthrospira "
                "and class 1 Chlorella")
    mapping = {}
    for model_id, name in names.items():
        lower = name.lower()
        if any(w in lower for w in TARGET_WORDS):
            mapping[model_id] = config.TARGET_CLASS_ID
        elif any(w in lower for w in CONTAMINANT_WORDS):
            mapping[model_id] = config.CONTAMINANT_CLASS_ID
        else:
            mapping[model_id] = OTHER_CLASS_ID
    found = set(mapping.values())
    if config.TARGET_CLASS_ID not in found or config.CONTAMINANT_CLASS_ID not in found:
        listed = ", ".join(f"{i}={n}" for i, n in sorted(names.items())[:10])
        raise ModelError(f"the model's classes ({listed}) need one named Arthrospira (or Spirulina) "
                         "and one named Chlorella")
    others = [n for i, n in names.items() if mapping[i] == OTHER_CLASS_ID]
    warning = f"classes not counted: {', '.join(others)}" if others else None
    return mapping, warning


def output_layout(shape, num_classes, end2end=False):
    """Work out the output layout from the tensor shape. Raises ModelError if it's unusable."""
    dims = [int(d) for d in shape]
    if len(dims) == 3 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) != 2:
        raise ModelError(f"the model's output shape {list(shape)} isn't a YOLO detection output")
    rows, cols = dims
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


def _rows_for(values, layout, num_classes):
    arr = values[0] if values.ndim == 3 and values.shape[0] == 1 else values
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D or [1, ...] output tensor, got shape {values.shape}")
    expected = {"yolov8": (4 + num_classes, None), "yolov5": (None, 5 + num_classes),
                "yolov8_transposed": (None, 4 + num_classes), "end2end": (None, 6)}[layout]
    if (expected[0] is not None and arr.shape[0] != expected[0]) or \
            (expected[1] is not None and arr.shape[1] != expected[1]):
        raise ValueError(f"output shape {values.shape} doesn't match the {layout} layout")
    return arr.T if layout == "yolov8" else arr


def _auto_layout(values, num_classes):
    arr = values[0] if values.ndim == 3 and values.shape[0] == 1 else values
    if values.ndim == 3 and values.shape[0] != 1:
        raise ValueError(f"expected batch size 1, got shape {values.shape}")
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

    if layout == "end2end":
        confidence = rows[:, 4]
        best_class = rows[:, 5].astype(int)
        x1, y1, x2, y2 = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)
    else:
        boxes = rows[:, 0:4]
        class_scores = rows[:, 5:] if layout == "yolov5" else rows[:, 4:]
        best_class = np.argmax(class_scores, axis=1)
        confidence = class_scores[np.arange(len(rows)), best_class]
        if layout == "yolov5":
            confidence = confidence * rows[:, 4]

    keep = confidence >= conf_threshold
    if not np.any(keep):
        return []
    boxes, confidence, best_class = boxes[keep], confidence[keep], best_class[keep]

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


def find_model(configured_path):
    """Return the model file to use.

    Uses `configured_path` if it exists. Otherwise looks in its folder for a
    single .tflite file, so a model can be dropped in under any name. Raises
    ModelError with advice if there's no usable file.
    """
    if os.path.isfile(configured_path):
        return configured_path
    folder = os.path.dirname(configured_path) or "."
    try:
        files = sorted(os.listdir(folder))
    except OSError:
        raise ModelError(f"model folder {folder} doesn't exist") from None
    tflite = [f for f in files if f.lower().endswith(".tflite")]
    if len(tflite) == 1:
        return os.path.join(folder, tflite[0])
    if len(tflite) > 1:
        # An Ultralytics INT8 export alongside other versions: prefer the 8-bit one.
        int8 = [f for f in tflite if "int8" in f.lower() or "integer_quant" in f.lower()]
        if len(int8) == 1:
            return os.path.join(folder, int8[0])
        raise ModelError(f"several models in {folder} ({', '.join(tflite)}); keep one, "
                         "or set model.path in the settings")
    other = [f for f in files if f.lower().endswith((".pt", ".onnx", ".h5", ".keras"))]
    if other:
        raise ModelError(f"{other[0]} isn't a .tflite file. Convert it on Google Colab or Linux with "
                         "`python tools/export_model.py " + other[0] + " --data data.yaml`, "
                         "then put the .tflite file in models/")
    raise ModelError(f"no model yet: nothing at {configured_path}; put the .tflite file in {folder}")


class TFLiteDetector:
    mode = "model"

    def __init__(self, model_path=config.MODEL_PATH, interpreter_factory=load_interpreter,
                 conf_threshold=config.CONF_THRESHOLD, iou_threshold=config.NMS_IOU_THRESHOLD,
                 letterbox=True):
        self.path = model_path
        self.metadata = read_metadata(model_path)
        self.class_map, self.class_warning = class_mapping(self.metadata.get("names"))
        num_classes = len(self.metadata["names"]) if self.metadata.get("names") else config.NUM_CLASSES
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
        self.num_classes = num_classes
        self.layout = output_layout(self._output["shape"], num_classes, bool(self.metadata.get("end2end")))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.letterbox = letterbox
        self._letterbox_params = None

    @property
    def mtime(self):
        try:
            return os.path.getmtime(self.path)
        except OSError:
            return None

    def describe(self):
        names = self.metadata.get("names") or {}
        labels = {config.TARGET_CLASS_ID: "Arthrospira", config.CONTAMINANT_CLASS_ID: "Chlorella",
                  OTHER_CLASS_ID: "not counted"}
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
            log.error("Skipping frame: couldn't decode model output (%s)", exc)
            return None
        return [Detection(d.x1, d.y1, d.x2, d.y2, self.class_map.get(d.class_id, OTHER_CLASS_ID), d.confidence)
                for d in found]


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
                class_id = config.CONTAMINANT_CLASS_ID
            else:
                class_id = config.TARGET_CLASS_ID
            bw, bh = rng.randint(12, 40), rng.randint(12, 40)
            x, y = rng.randint(0, max(0, w - bw - 1)), rng.randint(0, max(0, h - bh - 1))
            detections.append(Detection(x, y, x + bw, y + bh, class_id, round(rng.uniform(0.6, 0.99), 3)))
        return detections


def annotate(frame, detections):
    img = frame.copy()
    for d in detections:
        color = config.CLASS_COLORS_BGR.get(d.class_id, (200, 200, 200))
        cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), color, 2)
    return img
