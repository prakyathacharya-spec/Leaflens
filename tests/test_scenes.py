"""Same-scene photos (bursts, video frames) must stay on one side of the split."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.data.prepare_data import SPLITS, ImageRecord, check_no_leakage, split_by_scene
from src.data.scenes import group_scenes, link


def scene(seed: int, shift: int) -> np.ndarray:
    """A detailed made-up scene, seen from a slightly moved camera."""
    rng = np.random.default_rng(seed)
    canvas = np.full((420, 420, 3), rng.integers(40, 90), np.uint8)
    for _ in range(160):
        centre = tuple(int(v) for v in rng.integers(0, 420, 2))
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(canvas, centre, int(rng.integers(4, 18)), colour, -1)
    return canvas[shift : shift + 320, shift : shift + 320]


def test_photos_of_one_scene_share_a_group(tmp_path: Path):
    paths = []
    for seed in range(4):
        for shift in (0, 25, 50):
            path = tmp_path / f"{seed}_{shift}.png"
            cv2.imwrite(str(path), scene(seed, shift))
            paths.append(path)
    groups, _ = group_scenes(paths)
    assert len(set(groups)) == 4
    for start in range(0, 12, 3):
        assert len(set(groups[start : start + 3])) == 1


def test_links_are_followed_through_the_chain():
    groups = link(4, [(0, 1, 30), (1, 2, 30), (2, 3, 10)], min_matches=15)
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_split_never_divides_a_scene_and_fills_every_split():
    records = []
    for number, size in enumerate([60, 20, 8, 5, 4, 3]):
        for i in range(size):
            name = f"{number}_{i}"
            records.append(ImageRecord(Path(name), "rose", name, len(records) << 20, scene=f"rose/{number}"))
    split_by_scene(records, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=42)
    for number in range(6):
        assert len({r.split for r in records if r.scene == f"rose/{number}"}) == 1
    counts = {s: sum(r.split == s for r in records) for s in SPLITS}
    assert counts["train"] >= 60 and min(counts.values()) >= 3


def test_leak_check_notices_a_divided_scene():
    a = ImageRecord(Path("a"), "rose", "a", 0, split="train", scene="rose/1")
    b = ImageRecord(Path("b"), "rose", "b", 2**64 - 1, split="test", scene="rose/1")
    assert check_no_leakage([a, b], max_distance=4)
