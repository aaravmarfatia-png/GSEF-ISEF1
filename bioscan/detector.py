"""Runs the quantized TFLite model and turns its output into cell detections.

decode_output() accepts the two common YOLO export layouts and tells them
apart by shape:

  YOLOv8 / YOLO11 (Ultralytics):  [1, 4 + C, N]   cx, cy, w, h, class scores
  YOLOv5:                         [1, N, 5 + C]   cx, cy, w, h, objectness, class scores

Check a new model with `python -m bioscan.detector models/model.tflite`
before trusting its counts.
"""

import logging
import random
from dataclasses import dataclass

import cv2
import numpy as np

from . import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    confidence: float


def _to_rows(arr, num_classes):
    """Return (rows, has_objectness) with one prediction per row."""
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D or [1, ...] output tensor, got shape {arr.shape}")

    v8_channels = 4 + num_classes
    v5_channels = 5 + num_classes
    if arr.shape[0] == v8_channels and arr.shape[1] != v8_channels:
        return arr.T, False
    if arr.shape[1] == v5_channels:
        return arr, True
    if arr.shape[1] == v8_channels:
        return arr, False
    raise ValueError(
        f"output shape {arr.shape} matches neither YOLOv8 [{v8_channels}, N] "
        f"nor YOLOv5 [N, {v5_channels}] for {num_classes} classes"
    )


def decode_output(raw, out_quant, orig_w, orig_h,
                  input_size=config.INPUT_SIZE,
                  num_classes=config.NUM_CLASSES,
                  conf_threshold=config.CONF_THRESHOLD,
                  iou_threshold=config.NMS_IOU_THRESHOLD):
    """Decode a raw YOLO output tensor into detections in frame pixels.

    out_quant is the output's (scale, zero_point), or None for float output.
    Raises ValueError for a tensor shape it doesn't recognise.
    """
    values = np.asarray(raw).astype(np.float32)
    # TFLite reports a scale of 0 for tensors that aren't quantized.
    if out_quant is not None and out_quant[0] != 0:
        scale, zero_point = out_quant
        values = (values - float(zero_point)) * float(scale)

    rows, has_objectness = _to_rows(values, num_classes)
    if rows.shape[0] == 0:
        return []

    boxes = rows[:, 0:4]
    class_scores = rows[:, 5:] if has_objectness else rows[:, 4:]
    best_class = np.argmax(class_scores, axis=1)
    confidence = class_scores[np.arange(len(rows)), best_class]
    if has_objectness:
        confidence = confidence * rows[:, 4]

    keep = confidence >= conf_threshold
    if not np.any(keep):
        return []
    boxes, confidence, best_class = boxes[keep], confidence[keep], best_class[keep]

    # Ultralytics TFLite exports give boxes as fractions of the input size.
    if float(np.max(np.abs(boxes))) <= 1.5:
        boxes = boxes * float(input_size)

    sx = orig_w / float(input_size)
    sy = orig_h / float(input_size)
    cx, cy, bw, bh = boxes[:, 0] * sx, boxes[:, 1] * sy, boxes[:, 2] * sx, boxes[:, 3] * sy
    x1 = np.clip(cx - bw / 2, 0, orig_w)
    y1 = np.clip(cy - bh / 2, 0, orig_h)
    x2 = np.clip(cx + bw / 2, 0, orig_w)
    y2 = np.clip(cy + bh / 2, 0, orig_h)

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


class TFLiteDetector:
    mode = "model"

    def __init__(self, model_path=config.MODEL_PATH, interpreter_factory=load_interpreter,
                 conf_threshold=config.CONF_THRESHOLD, iou_threshold=config.NMS_IOU_THRESHOLD):
        self.interpreter = interpreter_factory(model_path)
        self.interpreter.allocate_tensors()
        self._input = self.interpreter.get_input_details()[0]
        self._output = self.interpreter.get_output_details()[0]
        self.input_h, self.input_w = int(self._input["shape"][1]), int(self._input["shape"][2])
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def preprocess(self, frame):
        rgb = cv2.cvtColor(cv2.resize(frame, (self.input_w, self.input_h)), cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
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
            return decode_output(raw, self._output.get("quantization"), w, h,
                                 input_size=self.input_w,
                                 conf_threshold=self.conf_threshold,
                                 iou_threshold=self.iou_threshold)
        except (ValueError, IndexError, TypeError, cv2.error) as exc:
            # One bad output tensor shouldn't stop a scan. Returning None tells
            # the scanner to leave this frame out of the counts.
            log.error("Skipping frame: couldn't decode model output (%s)", exc)
            return None


class StubDetector:
    """Makes up repeatable detections so the system can be demoed without a model.

    The display shows "STUB MODEL" while this is in use.
    """

    mode = "stub"

    def __init__(self, contaminant_fraction=0.02, cells_per_frame=(20, 40), seed=7):
        self.contaminant_fraction = contaminant_fraction
        self.cells_per_frame = cells_per_frame
        self._rng = random.Random(seed)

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


if __name__ == "__main__":
    import sys

    interpreter = load_interpreter(sys.argv[1] if len(sys.argv) > 1 else config.MODEL_PATH)
    interpreter.allocate_tensors()
    for kind, details in (("input", interpreter.get_input_details()),
                          ("output", interpreter.get_output_details())):
        for d in details:
            print(f"{kind}: shape={list(d['shape'])} dtype={d['dtype'].__name__} quant={d['quantization']}")
