import argparse
import os

os.environ.setdefault("YOLO_OFFLINE", "1")

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "spirulina": ("yolov8n-obb.yaml", "obb", "spirulina/data.yaml"),
    "chlorella": ("yolov8n.yaml", "detect", "chlorella/data.yaml"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("species", choices=sorted(MODELS))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--fraction", type=float, default=1.0, help="share of training photos to use (for a trial run)")
    p.add_argument("--name", help="run folder name (default: <species>_scratch)")
    args = p.parse_args()

    config, task, data = MODELS[args.species]
    model = YOLO(config, task=task)
    model.train(
        data=os.path.join(HERE, data), task=task, epochs=args.epochs, patience=40, imgsz=640, batch=8,
        device="mps", workers=4, cache="ram", seed=0, deterministic=True, pretrained=False,
        fraction=args.fraction, plots=False, project=os.path.join(HERE, "runs"),
        name=args.name or f"{args.species}_scratch", exist_ok=True, verbose=True,
    )


if __name__ == "__main__":
    main()
