"""Dataset pipeline: T6 (duplicates never leak across splits) + preprocessing."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.data.prepare_data import prepare_dataset
from src.data.preprocess import NORMALISE_SCALE, preprocess_for_keras, resize_image


def smooth_image(seed: int, size: int = 160) -> np.ndarray:
    """A random but smooth picture (blurry colour blobs), unique per seed."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


def write(path: Path, image_bgr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image_bgr)
    return path


def make_raw_dataset(raw: Path) -> dict[str, Path]:
    """Two species x 12 photos, plus planted duplicates and a corrupt file."""
    for c, label in enumerate(["rose", "tulip"]):
        for i in range(12):
            write(raw / label / f"{label}_{i:02d}.jpg", smooth_image(100 * c + i))
    planted = {}
    # exact copy with a new name
    planted["exact"] = raw / "rose" / "rose_copy.jpg"
    shutil.copy(raw / "rose" / "rose_00.jpg", planted["exact"])
    # near duplicate: brighter, smaller and re-saved as PNG
    near = cv2.resize(cv2.convertScaleAbs(smooth_image(1), alpha=1.0, beta=12), (140, 140))
    planted["near"] = write(raw / "rose" / "rose_01_edited.png", near)
    # the same photo filed under the wrong species
    planted["cross"] = raw / "tulip" / "actually_rose.jpg"
    shutil.copy(raw / "rose" / "rose_02.jpg", planted["cross"])
    # junk
    (raw / "rose" / "broken.jpg").write_bytes(b"not really a jpeg")
    (raw / "tulip" / "notes.txt").write_text("hello")
    return planted


def test_t6_duplicates_are_caught_before_split(tmp_config):
    paths = tmp_config["_paths"]
    planted = make_raw_dataset(paths.raw_dir)
    report = prepare_dataset(tmp_config)

    dup = report["duplicates_removed"]
    assert dup["exact"] >= 2  # the copy + the cross-class copy
    assert dup["near"] >= 1
    assert dup["cross_class"] >= 1
    removed = {Path(d["removed"]).name for d in dup["details"]}
    assert {p.name for p in planted.values()} <= removed

    skipped = {Path(s["file"]).name for s in report["skipped_files"]}
    assert {"broken.jpg", "notes.txt"} <= skipped

    # No image content may appear in two different splits.
    with open(paths.processed_dir / "split.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    split_of_md5: dict[str, str] = {}
    for row in rows:
        assert split_of_md5.setdefault(row["md5"], row["split"]) == row["split"]
    hashes = [(int(r["dhash"], 16), r["split"]) for r in rows]
    for i, (a, split_a) in enumerate(hashes):
        for b, split_b in hashes[i + 1 :]:
            if split_a != split_b:
                assert bin(a ^ b).count("1") > tmp_config["data"]["near_duplicate_max_distance"]


def test_split_is_stratified_and_labels_saved(tmp_config):
    paths = tmp_config["_paths"]
    make_raw_dataset(paths.raw_dir)
    report = prepare_dataset(tmp_config)
    assert json.loads(paths.class_names.read_text()) == ["rose", "tulip"]
    for counts in report["per_class"].values():
        assert counts["val"] >= 1 and counts["test"] >= 1
        assert counts["train"] > counts["val"]
    for split in ("train", "val", "test"):
        assert (paths.processed_dir / split / "rose").is_dir()
    info = json.loads(paths.plant_info.read_text())
    assert info["tulip"]["verified"] is False and info["tulip"]["watering"] == ""


def test_preprocessing_is_identical_for_training_and_prediction():
    """Training normalises cached uint8 images with NORMALISE_SCALE; prediction
    calls preprocess_for_keras. Both must give the same numbers."""
    image = smooth_image(7, size=300)
    training_path = resize_image(image, 224).astype(np.float32) * NORMALISE_SCALE
    prediction_path = preprocess_for_keras(image, 224)
    assert prediction_path.shape == (224, 224, 3)
    assert prediction_path.dtype == np.float32
    assert 0.0 <= prediction_path.min() and prediction_path.max() <= 1.0
    np.testing.assert_array_equal(training_path, prediction_path)
