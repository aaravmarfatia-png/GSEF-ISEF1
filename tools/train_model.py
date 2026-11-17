"""Train a YOLOv8 model from a Roboflow dataset and export the .tflite file the Pi runs.

Run this on Google Colab (Runtime > Change runtime type > GPU) or a Linux
computer with a GPU:

    pip install ultralytics
    python tools/train_model.py "Spirulina Detection/data.yaml"
    python tools/train_model.py "Chlorella Detection/data.yaml"

It looks at the label files to pick the model type: rotated boxes (YOLOv8 OBB,
which is how the Spirulina dataset is labelled) or ordinary boxes. When it
finishes it prints the .tflite file to copy into models/ on the Pi.

The class names in data.yaml are stored in the model and tell the scanner which
species it detects, so keep them as "Spirulina" (or "Arthrospira") and "Chlorella".
"""

import argparse
import glob
import os
import sys

TARGET_WORDS = ("arthrospira", "spirulina", "platensis")
CONTAMINANT_WORDS = ("chlorella", "vulgaris")


def label_task(dataset_dir):
    """'obb' if most label lines are rotated boxes or outlines (9+ numbers), else 'detect'."""
    lengths = []
    for path in glob.glob(os.path.join(dataset_dir, "*", "labels", "*.txt"))[:300]:
        with open(path) as fh:
            lengths += [len(line.split()) for line in fh if line.strip()]
    if not lengths:
        raise SystemExit(f"No label files found under {dataset_dir}/*/labels/")
    return "obb" if sum(n >= 9 for n in lengths) > len(lengths) / 2 else "detect"


def check_names(names):
    found = [any(w in str(n).lower() for w in TARGET_WORDS + CONTAMINANT_WORDS) for n in names.values()]
    return any(found)


def main(argv=None):
    p = argparse.ArgumentParser(description="Train YOLOv8 on a dataset and export an 8-bit .tflite.")
    p.add_argument("data", help="the dataset's data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--size", default="n", choices=["n", "s", "m"], help="model size: n (fastest on a Pi), s, m")
    p.add_argument("--task", choices=["obb", "detect"], help="default: worked out from the labels")
    args = p.parse_args(argv)

    from ultralytics import YOLO

    data = os.path.abspath(args.data)
    task = args.task or label_task(os.path.dirname(data))
    weights = f"yolov8{args.size}{'-obb' if task == 'obb' else ''}.pt"
    print(f"Training {weights} ({'rotated boxes' if task == 'obb' else 'ordinary boxes'}) on {data}")

    model = YOLO(weights)
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, task=task)
    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    trained = YOLO(best)
    if not check_names(trained.names):
        print(f"Warning: class names {trained.names} don't mention Spirulina/Arthrospira or Chlorella; "
              "the scanner won't know which species this model detects.")

    try:
        out = trained.export(format="litert", quantize=8, data=data, imgsz=args.imgsz)   # Ultralytics 8.4+
    except Exception as exc:
        print(f"New-style export didn't work ({exc}); trying the older TFLite export...")
        out = trained.export(format="tflite", int8=True, data=data, imgsz=args.imgsz)

    print()
    print(f"Trained weights: {best}")
    print(f"Model for the Pi: {out}")
    print("If that is a folder, use the file in it ending in _int8.tflite (or _full_integer_quant.tflite).")
    print("Copy it into models/ on the Pi. Then check it with: python -m bioscan.check_model --image slide.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
