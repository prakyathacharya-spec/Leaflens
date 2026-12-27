"""Speed: T8 (one prediction takes 1 second or less on CPU).

Uses the trained model if there is one. Otherwise it builds an untrained model
with the same architecture, which is just as fast as a trained one.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.config import load_config
from tests.conftest import leaf_photo

LIMIT_SECONDS = 1.0


def build_predictor(tmp_path):
    from src.models.predictor import KerasPredictor, find_trained_model, load_predictor

    config = load_config()
    if find_trained_model(config) is not None:
        predictor, _ = load_predictor(config)
        if not predictor.demo:
            return predictor
    pytest.importorskip("tensorflow")
    from src.models.keras_model import build_model

    size = int(config["preprocess"]["keras_size"])
    model, _ = build_model(10, {**config["keras"], "pretrained": False}, size)
    weights = tmp_path / "speed_test.keras"
    model.save(weights)
    return KerasPredictor(weights, [f"species_{i}" for i in range(10)], size)


def test_t8_prediction_under_one_second_on_cpu(tmp_path):
    predictor = build_predictor(tmp_path)
    predictor.warmup()  # the API also warms up once at start-up
    image = leaf_photo(1024)  # a typical phone photo size
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        probs = predictor.predict_probs(image)
        timings.append(time.perf_counter() - start)
    assert probs.shape == (len(predictor.class_names),)
    assert np.isclose(probs.sum(), 1.0, atol=1e-3)
    median = sorted(timings)[len(timings) // 2]
    print(f"\n{predictor.backend} prediction: median {median * 1000:.0f} ms, worst {max(timings) * 1000:.0f} ms")
    assert median <= LIMIT_SECONDS
