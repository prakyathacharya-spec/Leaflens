"""Shared test helpers: fake predictors, sample images and a temporary config."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Paths, load_config  # noqa: E402
from src.models.predictor import BasePredictor  # noqa: E402


class FakePredictor(BasePredictor):
    """Returns fixed probabilities, so API logic can be tested without a model."""

    backend = "fake"

    def __init__(self, class_names: list[str], probs: list[float]) -> None:
        super().__init__(class_names)
        self.probs = np.array(probs, dtype=np.float32)

    def predict_probs(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.probs


def encode(image_rgb: np.ndarray, ext: str = ".jpg") -> bytes:
    ok, buffer = cv2.imencode(ext, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buffer.tobytes()


def leaf_photo(size: int = 320) -> np.ndarray:
    """A simple synthetic 'plant photo': green leaf shapes on soil."""
    image = np.full((size, size, 3), (70, 48, 30), np.uint8)  # dark soil
    for angle in range(0, 360, 45):
        cv2.ellipse(image, (size // 2, size // 2), (size // 3, size // 9), angle, 0, 360, (70, 175, 80), -1)
        cv2.ellipse(image, (size // 2, size // 2), (size // 3, 1), angle, 0, 360, (215, 240, 200), 2)  # leaf veins
    return image


def blank_photo(size: int = 320) -> np.ndarray:
    """A grey wall: no plant at all."""
    return np.full((size, size, 3), 128, np.uint8)


def wall_photo(size: int = 320) -> np.ndarray:
    """A textured brick wall: real detail, but no plant."""
    image = np.full((size, size, 3), (165, 95, 70), np.uint8)
    for y in range(0, size, 32):
        cv2.line(image, (0, y), (size, y), (225, 220, 210), 4)
        for x in range((y // 32 % 2) * 32, size, 64):
            cv2.line(image, (x, y), (x, y + 32), (225, 220, 210), 4)
    return image


@pytest.fixture
def api_client():
    """TestClient with a swappable predictor: call `use(predictor)` in the test."""
    from fastapi.testclient import TestClient

    from src.api.main import app, get_predictor

    def use(predictor: BasePredictor) -> TestClient:
        app.dependency_overrides[get_predictor] = lambda: predictor
        return TestClient(app)

    yield use
    app.dependency_overrides.clear()


@pytest.fixture
def tmp_config(tmp_path: Path) -> dict:
    """The real config, but every path points inside a temporary folder."""
    config = copy.deepcopy(load_config())
    folders = {
        "raw_dir": tmp_path / "raw",
        "processed_dir": tmp_path / "processed",
        "cache_dir": tmp_path / "cache",
        "plant_info": tmp_path / "plant_info.json",
        "models_dir": tmp_path / "models",
        "reports_dir": tmp_path / "reports",
        "experiments_db": tmp_path / "experiments.db",
    }
    for key in ("raw_dir", "processed_dir", "models_dir", "reports_dir"):
        folders[key].mkdir(parents=True)
    config["_paths"] = Paths(**folders)
    return config
