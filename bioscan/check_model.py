"""Check a model before trusting its counts.

    python -m bioscan.check_model                       # the model in models/
    python -m bioscan.check_model models/best_int8.tflite --image slide.jpg

Prints what is inside the file (classes, input size, output layout), times a
few runs, and with --image saves a copy of the picture with the detections
drawn on it (green = Arthrospira, red = Chlorella) to data/model_check.jpg.
Run it on the Pi, which has the TFLite runtime installed.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from . import config
from .detector import ModelError, TFLiteDetector, annotate, class_mapping, find_model, read_metadata
from .settings import load_settings


def _test_frame(image):
    if image:
        frame = cv2.imread(image)
        if frame is None:
            raise SystemExit(f"Couldn't read the image {image}")
        return frame, image
    sample = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples", "sample_field.mp4")
    cap = cv2.VideoCapture(sample)
    ok, frame = cap.read()
    cap.release()
    if ok:
        return frame, "the synthetic sample video (not real cells)"
    return np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), 200, np.uint8), "a blank frame"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bioscan.check_model", description=__doc__.split("\n")[0])
    p.add_argument("path", nargs="?", help="model file (default: the one in models/)")
    p.add_argument("--image", help="a real micrograph to try the model on")
    p.add_argument("--config", help="settings file")
    args = p.parse_args(argv)
    settings = load_settings(args.config)

    try:
        path = args.path or find_model(settings.path(settings.model_path))
    except ModelError as exc:
        print(f"FAIL  {exc}")
        return 1
    print(f"Model file: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

    meta = read_metadata(path)
    if meta:
        print(f"  made by: {meta.get('author', '?')} {meta.get('version', '')}, {meta.get('date', '')[:10]}")
        print(f"  task: {meta.get('task', '?')}, image size: {meta.get('imgsz', '?')}, "
              f"end-to-end: {meta.get('end2end', False)}")
        print(f"  classes: {meta.get('names')}")
    else:
        print("  no Ultralytics metadata in the file")

    try:
        _, warning = class_mapping(meta.get("names"))
    except ModelError as exc:
        print(f"FAIL  {exc}")
        return 1
    if warning:
        print(f"WARN  {warning}")

    try:
        detector = TFLiteDetector(path, conf_threshold=settings.conf_threshold)
    except (ModelError, ImportError) as exc:
        print(f"FAIL  {exc}")
        return 1
    print(f"OK    {detector.describe()}")
    print(f"      input {detector._input['dtype'].__name__} {list(detector._input['shape'])}, "
          f"output {detector._output['dtype'].__name__} {list(detector._output['shape'])}")

    frame, source = _test_frame(args.image)
    times = []
    detections = None
    for _ in range(5):
        start = time.perf_counter()
        detections = detector.detect(frame)
        times.append(time.perf_counter() - start)
    if detections is None:
        print("FAIL  the model's output couldn't be decoded")
        return 1
    target = sum(1 for d in detections if d.class_id == config.TARGET_CLASS_ID)
    contaminant = sum(1 for d in detections if d.class_id == config.CONTAMINANT_CLASS_ID)
    print(f"OK    ran on {source}: {target} Arthrospira, {contaminant} Chlorella, "
          f"{len(detections) - target - contaminant} other")
    print(f"      {np.median(times) * 1000:.0f} ms per frame (median of 5); "
          f"about {np.median(times) * 25:.0f} s of model time per 25-stop pass")
    if args.image:
        out = os.path.join(settings.data_path, "model_check.jpg")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, annotate(frame, detections))
        print(f"      saved {out}; check the boxes by eye")
    else:
        print("      For a real test, run again with --image and a photo of a slide.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
