"""Check the model(s) before trusting their counts.

    python -m bioscan.check_model                       # whatever is in models/
    python -m bioscan.check_model --image slide.jpg     # also try them on a real photo

Shows which model file(s) the scanner will use and which species each one
detects, prints what is inside each file (classes, input size, output layout),
times a few runs, and with --image saves a copy of the picture with the
detections drawn on it (green = Arthrospira, red = Chlorella) to
data/model_check.jpg. Run it on the Pi, which has the TFLite runtime.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from . import config
from .detector import (ModelError, MultiModelDetector, TFLiteDetector, annotate, model_classes, plan_models,
                       read_metadata, SPECIES_NAMES)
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


def _describe_file(path):
    meta = read_metadata(path)
    print(f"Model file: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    if meta:
        print(f"  made by: {meta.get('author', '?')} {meta.get('version', '')}, {str(meta.get('date', ''))[:10]}")
        print(f"  task: {meta.get('task', '?')}, image size: {meta.get('imgsz', '?')}, "
              f"end-to-end: {meta.get('end2end', False)}")
        print(f"  classes: {meta.get('names')}")
    else:
        print("  no Ultralytics metadata in the file")
    _, species, warning = model_classes(path, meta.get("names"))
    print(f"  detects: {' and '.join(SPECIES_NAMES[s] for s in sorted(species))}")
    if warning:
        print(f"WARN  {warning}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bioscan.check_model", description=__doc__.split("\n")[0])
    p.add_argument("path", nargs="*", help="model file(s) (default: what the scanner would use)")
    p.add_argument("--image", help="a real micrograph to try the model(s) on")
    p.add_argument("--config", help="settings file")
    args = p.parse_args(argv)
    s = load_settings(args.config)

    try:
        paths = args.path or plan_models(s.path(s.model_path),
                                         s.path(s.spirulina_path) if s.spirulina_path else "",
                                         s.path(s.chlorella_path) if s.chlorella_path else "")
        for path in paths:
            _describe_file(path)
        detectors = [TFLiteDetector(path, conf_threshold=s.conf_threshold) for path in paths]
    except (ModelError, ImportError, OSError) as exc:
        print(f"FAIL  {exc}")
        return 1
    for d in detectors:
        print(f"OK    {d.describe()}")
        print(f"      input {d._input['dtype'].__name__} {list(d._input['shape'])}, "
              f"output {d._output['dtype'].__name__} {list(d._output['shape'])}")
    detector = detectors[0] if len(detectors) == 1 else MultiModelDetector(detectors, s.cross_model_iou)

    frame, source = _test_frame(args.image)
    times = []
    detections = None
    for _ in range(5):
        start = time.perf_counter()
        detections = detector.detect(frame)
        times.append(time.perf_counter() - start)
    if detections is None:
        print("FAIL  a model's output couldn't be decoded")
        return 1
    target = sum(1 for d in detections if d.class_id == config.TARGET_CLASS_ID)
    contaminant = sum(1 for d in detections if d.class_id == config.CONTAMINANT_CLASS_ID)
    print(f"OK    ran on {source}: {target} Arthrospira, {contaminant} Chlorella")
    if isinstance(detector, MultiModelDetector) and detector.conflicts:
        print(f"      {detector.conflicts // 5} cell(s) per frame claimed by both models; the surer one was kept")
    median = float(np.median(times))
    print(f"      {median * 1000:.0f} ms per frame for {len(detectors)} model(s); "
          f"about {median * 25:.0f} s of model time per 25-stop pass")
    if args.image:
        out = os.path.join(s.data_path, "model_check.jpg")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, annotate(frame, detections))
        print(f"      saved {out}; check the boxes by eye")
    else:
        print("      For a real test, run again with --image and a photo of a slide.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
