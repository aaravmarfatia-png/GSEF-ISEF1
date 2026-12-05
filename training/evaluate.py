import glob
import json
import os
import time

os.environ.setdefault("YOLO_OFFLINE", "1")

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")
SPECIES = {
    "Spirulina": ("spirulina", "runs/spirulina_scratch/weights/best.pt"),
    "Chlorella vulgaris": ("chlorella", "runs/chlorella_scratch/weights/best.pt"),
}
CONF = 0.25


def labelled_count(image_path):
    label = image_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    label = os.path.splitext(label)[0] + ".txt"
    if not os.path.exists(label):
        return 0
    with open(label) as fh:
        return sum(1 for line in fh if len(line.split()) >= 5)


def evaluate(name, folder, weights):
    model = YOLO(os.path.join(HERE, weights))
    data = os.path.join(HERE, folder, "data.yaml")
    metrics = model.val(data=data, split="test", device="mps", plots=False, verbose=False, batch=8)
    box = metrics.box
    rows, times = [], []
    for image in sorted(glob.glob(os.path.join(HERE, folder, "test", "images", "*"))):
        start = time.perf_counter()
        result = model.predict(image, conf=CONF, device="mps", verbose=False)[0]
        times.append(time.perf_counter() - start)
        found = result.obb if result.obb is not None else result.boxes
        rows.append({"species": name, "image": os.path.basename(image),
                     "manual": labelled_count(image), "model": len(found)})
    summary = {
        "species": name, "weights": weights, "test_photos": len(rows),
        "mAP50": float(box.map50), "mAP50_95": float(box.map), "precision": float(box.mp),
        "recall": float(box.mr), "conf": CONF,
        "mac_ms_per_photo_median": 1000 * sorted(times)[len(times) // 2],
        "manual_total": sum(r["manual"] for r in rows), "model_total": sum(r["model"] for r in rows),
    }
    return rows, summary


def main():
    os.makedirs(OUT, exist_ok=True)
    all_rows, summaries = [], []
    for name, (folder, weights) in SPECIES.items():
        if not os.path.exists(os.path.join(HERE, weights)):
            print(f"skipping {name}: no {weights} yet")
            continue
        rows, summary = evaluate(name, folder, weights)
        all_rows += rows
        summaries.append(summary)
        print(json.dumps(summary, indent=1))
    with open(os.path.join(OUT, "model_eval_counts.csv"), "w") as fh:
        fh.write("species,image,manual,model\n")
        for r in all_rows:
            fh.write(f"{r['species']},\"{r['image']}\",{r['manual']},{r['model']}\n")
    with open(os.path.join(OUT, "model_eval_summary.json"), "w") as fh:
        json.dump(summaries, fh, indent=1)
    print(f"Wrote {OUT}/model_eval_counts.csv and model_eval_summary.json")


if __name__ == "__main__":
    main()
