"""tools/prepare_chlorella.py: split, merged classes, originals, source untouched."""

import importlib.util
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_chlorella", ROOT / "tools" / "prepare_chlorella.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def make_source(root, counts={"distinct": 20, "clusters": 10}):
    for group, n in counts.items():
        for sub in ("bbs", "images"):
            (root / group / sub).mkdir(parents=True)
        (root / "original_images" / group).mkdir(parents=True)
        for i in range(1, n + 1):
            (root / group / "bbs" / f"{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.05 0.05")
            (root / "original_images" / group / f"{i}.png").write_bytes(f"{group}-{i}".encode())


def test_split_classes_and_originals(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    make_source(src)
    before = sorted(str(p.relative_to(src)) for p in src.rglob("*"))
    summary = prep.prepare(str(src), str(out), seed=0)

    assert {k: v["images"] for k, v in summary.items()} == {"train": 24, "valid": 3, "test": 3}
    assert sum(v["cells"] for v in summary.values()) == 60
    names = {split: sorted(os.listdir(out / split / "images")) for split in ("train", "valid", "test")}
    everything = [n for v in names.values() for n in v]
    assert len(everything) == len(set(everything)) == 30                  # no photo in two splits
    assert any(n.startswith("clusters_") for n in names["valid"] + names["test"])
    label = (out / "train" / "labels" / names["train"][0].replace(".png", ".txt")).read_text()
    assert all(line.startswith("0 ") for line in label.splitlines())      # class 1 merged into Chlorella
    image = out / "train" / "images" / names["train"][0]
    group, number = names["train"][0][:-4].split("_")
    assert image.read_bytes() == f"{group}-{number}".encode()             # the full-size original
    assert "0: Chlorella vulgaris" in (out / "data.yaml").read_text()
    assert sorted(str(p.relative_to(src)) for p in src.rglob("*")) == before   # source unchanged


def test_same_seed_same_split(tmp_path):
    make_source(tmp_path / "src")
    prep.prepare(str(tmp_path / "src"), str(tmp_path / "a"), seed=3)
    prep.prepare(str(tmp_path / "src"), str(tmp_path / "b"), seed=3)
    assert sorted(os.listdir(tmp_path / "a" / "test" / "images")) == sorted(os.listdir(tmp_path / "b" / "test" / "images"))
