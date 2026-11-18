"""Re-split a Roboflow YOLO export so no photo is in both training and testing.

    python tools/dedup_split.py ~/Downloads/"Spirulina Detection" training/spirulina

Roboflow exports can contain the same photo several times (uploaded twice, or
at two sizes), and its random split can put the copies in different splits.
A model is then tested on photos it trained on, and its test scores come out
too high. This script:

- groups copies of the same photo by their original file name (Roboflow keeps
  it in front of "_jpg.rf.<hash>"). With --pixels it also groups photos whose
  fine detail matches above that correlation; check the right cutoff for your
  photos first, because fields with the same lighting and background can look
  alike in coarse comparisons
- keeps one photo per group (the largest), with its labels
- splits the groups 80/10/10 with a fixed seed
- hard-links the images (no extra disk space) and never changes the source

The data.yaml it writes has no `path:` line, so the folder can be zipped and
moved (e.g. to Colab); Ultralytics finds the images next to data.yaml.
"""

import argparse
import glob
import os
import random
import re
import shutil
import sys

import cv2
import numpy as np

SPLITS = ("train", "valid", "test")


def original_name(path):
    """'Image_937_jpg.rf.o5lV1KMO.jpg' -> 'Image_937' (Roboflow appends _jpg.rf.<hash>)."""
    name = os.path.basename(path)
    return re.sub(r"_(jpe?g|png|bmp)\.rf\.[^.]+\.\w+$", "", name, flags=re.IGNORECASE)


def thumbnail(path):
    """Fine-detail signature: lighting removed, so only the cells themselves are compared."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"couldn't read {path}")
    small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = small - cv2.GaussianBlur(small, (0, 0), 6)
    return (detail - detail.mean()) / (detail.std() + 1e-6), image.shape[0] * image.shape[1]


def read_names(data_yaml):
    names, inside = {}, False
    with open(data_yaml) as fh:
        for line in fh:
            if line.strip().startswith("names:"):
                inside = True
                continue
            if inside:
                m = re.match(r"\s+(\d+)\s*:\s*(.+)", line)
                if not m:
                    break
                names[int(m.group(1))] = m.group(2).strip().strip("'\"")
    return names


def group_photos(items, threshold=None, use_names=True):
    """Union-find over photos that share an original name (and, with a threshold, matching detail)."""
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    if use_names:
        first = {}
        for i, item in enumerate(items):
            first.setdefault(item["name"], i)
            union(i, first[item["name"]])
    if threshold is not None:
        sig = np.stack([item["thumb"].ravel() for item in items])
        sim = sig @ sig.T / sig.shape[1]
        for i, j in zip(*np.where(np.triu(sim, 1) > threshold)):
            union(int(i), int(j))
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def dedup_split(source, out, seed=0, threshold=None, use_names=True, names=None):
    items = []
    for split in SPLITS:
        for image in sorted(glob.glob(os.path.join(source, split, "images", "*"))):
            label = os.path.join(source, split, "labels", os.path.splitext(os.path.basename(image))[0] + ".txt")
            thumb, area = thumbnail(image)
            items.append({"image": image, "label": label, "name": original_name(image), "thumb": thumb,
                          "area": area})
    if not items:
        raise SystemExit(f"no images under {source}/{{train,valid,test}}/images")
    groups = group_photos(items, threshold, use_names)
    groups.sort(key=lambda g: min(items[i]["image"] for i in g))
    random.Random(seed).shuffle(groups)
    n_valid, n_test = round(len(groups) * 0.1), round(len(groups) * 0.1)
    assignment = {"valid": groups[:n_valid], "test": groups[n_valid:n_valid + n_test],
                  "train": groups[n_valid + n_test:]}

    if os.path.exists(out):
        shutil.rmtree(out)
    summary = {}
    for split, split_groups in assignment.items():
        os.makedirs(os.path.join(out, split, "images"))
        os.makedirs(os.path.join(out, split, "labels"))
        for group in split_groups:
            keep = items[max(group, key=lambda i: (items[i]["area"], items[i]["image"]))]
            dst = os.path.join(out, split, "images", os.path.basename(keep["image"]))
            try:
                os.link(keep["image"], dst)
            except OSError:
                shutil.copy2(keep["image"], dst)
            label_dst = os.path.join(out, split, "labels", os.path.splitext(os.path.basename(dst))[0] + ".txt")
            if os.path.exists(keep["label"]):
                shutil.copy2(keep["label"], label_dst)
            else:
                open(label_dst, "w").close()
        summary[split] = len(split_groups)

    names = names or read_names(os.path.join(source, "data.yaml")) or {0: "object"}
    with open(os.path.join(out, "data.yaml"), "w") as fh:
        fh.write("train: train/images\nval: valid/images\ntest: test/images\nnames:\n")
        for k in sorted(names):
            fh.write(f"  {k}: {names[k]}\n")
    return {"source_images": len(items), "unique_photos": len(groups), "split": summary}


def main(argv=None):
    p = argparse.ArgumentParser(description="Re-split a YOLO export with no photo in two splits.")
    p.add_argument("source", help="the Roboflow export folder (with train/valid/test and data.yaml)")
    p.add_argument("out", help="where to write the new training set, e.g. training/spirulina")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pixels", type=float, metavar="CORR",
                   help="also group photos whose fine detail correlates above CORR (e.g. 0.9)")
    p.add_argument("--ignore-names", action="store_true",
                   help="don't group by file name (use when different photos share file names)")
    args = p.parse_args(argv)
    result = dedup_split(args.source, args.out, args.seed, args.pixels, not args.ignore_names)
    print(f"{result['source_images']} images in the export -> {result['unique_photos']} distinct photos")
    print("split: " + ", ".join(f"{k} {v}" for k, v in result["split"].items()))
    print(f"Wrote {os.path.join(args.out, 'data.yaml')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
