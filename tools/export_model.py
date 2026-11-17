"""Convert trained YOLOv8 weights (best.pt) into the 8-bit .tflite file the Pi runs.

Run this on Google Colab or a Linux computer, not on the Pi, and not on a Mac
with Python 3.13 or newer (Ultralytics can't export TFLite there):

    pip install ultralytics
    python tools/export_model.py best.pt --data data.yaml

data.yaml is the dataset file from training; its images are used to calibrate
the 8-bit conversion. Use the same image size you trained with (default 640).
Copy the .tflite file it prints into models/ on the Pi; the scanner picks it
up within a few seconds.
"""

import argparse
import sys

TARGET_WORDS = ("arthrospira", "spirulina", "platensis")
CONTAMINANT_WORDS = ("chlorella", "vulgaris")


def check_names(names):
    lowered = [str(n).lower() for n in names.values()]
    has_target = any(any(w in n for w in TARGET_WORDS) for n in lowered)
    has_contaminant = any(any(w in n for w in CONTAMINANT_WORDS) for n in lowered)
    return has_target or has_contaminant      # one model per species is fine


def main(argv=None):
    p = argparse.ArgumentParser(description="Export YOLOv8 weights to an 8-bit TFLite model.")
    p.add_argument("weights", help="trained weights, e.g. runs/detect/train/weights/best.pt")
    p.add_argument("--data", required=True, help="the dataset's data.yaml (for 8-bit calibration)")
    p.add_argument("--imgsz", type=int, default=640, help="image size used in training (default 640)")
    args = p.parse_args(argv)

    from ultralytics import YOLO, __version__

    model = YOLO(args.weights)
    print(f"Ultralytics {__version__}; classes: {model.names}")
    if not check_names(model.names):
        print("These class names don't include Arthrospira (or Spirulina) or Chlorella. The scanner uses the "
              "names to tell which species a model detects, so rename the classes in data.yaml and retrain, "
              "or check you picked the right weights.")
        return 1

    try:
        # Ultralytics 8.4 and later
        out = model.export(format="litert", quantize=8, data=args.data, imgsz=args.imgsz)
    except Exception as exc:
        print(f"New-style export didn't work ({exc}); trying the older TFLite export...")
        out = model.export(format="tflite", int8=True, data=args.data, imgsz=args.imgsz)

    print()
    print(f"Done: {out}")
    print("If that is a folder, use the file in it ending in _int8.tflite (or _full_integer_quant.tflite).")
    print("Copy it into models/ on the Pi, then check it with: python -m bioscan.check_model --image slide.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
