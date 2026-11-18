"""tools/dedup_split.py: copies of a photo stay together, nothing leaks between splits."""

import importlib.util
import os
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dedup_split", ROOT / "tools" / "dedup_split.py")
dedup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dedup)


def photo(seed, size=(160, 120)):
    """A structured stand-in for a micrograph: random 'cells' on a plain background."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.full((h, w, 3), 200, np.uint8)
    for _ in range(25):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = max(2, int(rng.integers(w // 40, w // 12)))
        cv2.circle(img, (x, y), r, (60, 120, 60), -1)
    return img


def make_export(root, n_photos=40, copies=2):
    """A Roboflow-like export: each photo uploaded `copies` times, scattered over the splits."""
    splits = ["train", "valid", "test"]
    for s in splits:
        (root / s / "images").mkdir(parents=True)
        (root / s / "labels").mkdir(parents=True)
    k = 0
    for i in range(n_photos):
        for c in range(copies):
            split = splits[k % 3]
            k += 1
            stem = f"Image_{i}_jpg.rf.copy{c}"
            cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), photo(i))
            (root / split / "labels" / f"{stem}.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n")
    (root / "data.yaml").write_text("train: train/images\nval: valid/images\ntest: test/images\n\nnames: \n  0: Spirulina\n")


def stems(folder, split):
    return {dedup.original_name(p) for p in os.listdir(folder / split / "images")}


def test_original_name():
    assert dedup.original_name("Image_937_jpg.rf.o5lV1KMOdxF2YaBhNmxw.jpg") == "Image_937"
    assert dedup.original_name("Photo_2023-11-13 11_12_28_919_JPG.rf.iHFQ.JPG") == "Photo_2023-11-13 11_12_28_919"


def test_copies_are_merged_and_nothing_leaks(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    make_export(src)
    result = dedup.dedup_split(str(src), str(out), seed=0)
    assert result["source_images"] == 80 and result["unique_photos"] == 40
    assert result["split"] == {"valid": 4, "test": 4, "train": 32}
    train, valid, test = (stems(out, s) for s in ("train", "valid", "test"))
    assert not (train & test) and not (train & valid) and not (valid & test)
    yaml = (out / "data.yaml").read_text()
    assert "0: Spirulina" in yaml and "path:" not in yaml
    assert len(os.listdir(out / "train" / "labels")) == 32


def test_pixel_grouping_is_opt_in(tmp_path):
    src = tmp_path / "src"
    make_export(src, n_photos=6, copies=1)
    # a resized copy under a different name only merges when asked to compare pixels
    img = photo(0, size=(320, 240))
    cv2.imwrite(str(src / "test" / "images" / "renamed_png.rf.x.png"), img)
    (src / "test" / "labels" / "renamed_png.rf.x.txt").write_text("")
    by_name = dedup.dedup_split(str(src), str(tmp_path / "a"))
    assert by_name["unique_photos"] == 7
    small = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(src / "train" / "images" / "Image_0_jpg.rf.copy0.jpg"), small)
    by_pixels = dedup.dedup_split(str(src), str(tmp_path / "b"), threshold=0.9)
    assert by_pixels["unique_photos"] == 6
