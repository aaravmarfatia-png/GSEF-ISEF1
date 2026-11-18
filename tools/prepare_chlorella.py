"""Turn the Chlorella photo set into a YOLO training set (train/valid/test + data.yaml).

    python tools/prepare_chlorella.py "models/Chlorella vulgaris Detection" training/chlorella

The source folder has `distinct/` and `clusters/` groups, each with `bbs/`
(YOLO box labels), plus the full-size photos in `original_images/`. This
script:

- uses the full-size originals, not the 640x640 copies (those are squashed
  from 4:3 to square, which distorts the cells; YOLO labels are fractions of
  the image, so they fit the originals unchanged)
- counts both label classes as Chlorella vulgaris (class 1 is also Chlorella)
- splits each group 80/10/10 with a fixed seed, so the split is the same
  every time and both groups appear in every split
- hard-links the images instead of copying them (no extra disk space) and
  never changes the source folder
"""

import argparse
import os
import random
import shutil
import sys

GROUPS = ("distinct", "clusters")
SPLITS = (("train", 0.8), ("valid", 0.1), ("test", 0.1))


def split_names(names, seed):
    names = sorted(names, key=lambda n: (len(n), n))
    random.Random(seed).shuffle(names)
    n_valid = round(len(names) * SPLITS[1][1])
    n_test = round(len(names) * SPLITS[2][1])
    return {"valid": names[:n_valid], "test": names[n_valid:n_valid + n_test],
            "train": names[n_valid + n_test:]}


def merged_labels(path):
    """All boxes as class 0 (Chlorella vulgaris); returns the label text and the box count."""
    lines = []
    with open(path) as fh:
        for line in fh:
            values = line.split()
            if len(values) == 5:
                lines.append(" ".join(["0"] + values[1:]))
    return "".join(f"{line}\n" for line in lines), len(lines)


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare(source, out, seed=0):
    if os.path.exists(out):
        shutil.rmtree(out)
    summary = {split: {"images": 0, "cells": 0} for split, _ in SPLITS}
    for group in GROUPS:
        label_dir = os.path.join(source, group, "bbs")
        image_dir = os.path.join(source, "original_images", group)
        names = [f[:-4] for f in os.listdir(label_dir) if f.endswith(".txt")]
        for split, members in split_names(names, seed).items():
            os.makedirs(os.path.join(out, split, "images"), exist_ok=True)
            os.makedirs(os.path.join(out, split, "labels"), exist_ok=True)
            for name in members:
                image = os.path.join(image_dir, f"{name}.png")
                if not os.path.exists(image):
                    raise SystemExit(f"missing original photo for label {group}/bbs/{name}.txt")
                stem = f"{group}_{name}"     # distinct/1 and clusters/1 are different photos
                link_or_copy(image, os.path.join(out, split, "images", f"{stem}.png"))
                text, cells = merged_labels(os.path.join(label_dir, f"{name}.txt"))
                with open(os.path.join(out, split, "labels", f"{stem}.txt"), "w") as fh:
                    fh.write(text)
                summary[split]["images"] += 1
                summary[split]["cells"] += cells
    with open(os.path.join(out, "data.yaml"), "w") as fh:
        # No path: line, so the folder can be zipped and moved; Ultralytics looks next to data.yaml.
        fh.write("train: train/images\nval: valid/images\ntest: test/images\n"
                 "names:\n  0: Chlorella vulgaris\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="Make a YOLO training set from the Chlorella photos.")
    p.add_argument("source", help='the Chlorella folder, e.g. "models/Chlorella vulgaris Detection"')
    p.add_argument("out", help="where to write the training set, e.g. training/chlorella")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    summary = prepare(args.source, args.out, args.seed)
    for split, s in summary.items():
        print(f"{split:5}: {s['images']} images, {s['cells']} labelled cells")
    print(f"Wrote {os.path.join(args.out, 'data.yaml')}. Train with: "
          f"python tools/train_model.py {os.path.join(args.out, 'data.yaml')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
