"""Evaluation: T7 (all metrics are produced and saved)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.evaluate import compute_metrics, save_report

NAMES = ["rose", "tulip", "lily"]


def one_hot_probs(predicted: list[int], n: int = 3) -> np.ndarray:
    probs = np.full((len(predicted), n), 0.05)
    probs[np.arange(len(predicted)), predicted] = 0.9
    return probs


def test_t7_evaluation_outputs_all_metrics(tmp_path):
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = [0, 1, 1, 1, 2, 0]
    metrics = compute_metrics(y_true, one_hot_probs(y_pred), NAMES)

    for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "top3_accuracy", "per_class", "confusion_matrix"):
        assert key in metrics
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    per_class = {c["label"]: c for c in metrics["per_class"]}
    assert set(per_class) == set(NAMES)
    assert per_class["tulip"]["recall"] == pytest.approx(1.0)
    assert per_class["tulip"]["precision"] == pytest.approx(2 / 3)
    assert {"precision", "recall", "f1", "support"} <= set(per_class["rose"])

    path = save_report({**metrics, "model": "keras"}, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["macro_f1"] == pytest.approx(metrics["macro_f1"])
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 1000
    assert (tmp_path / "per_class_recall.png").stat().st_size > 1000
    assert (tmp_path / "metrics_keras.json").exists()


def test_perfect_predictions_score_one():
    y = np.array([0, 1, 2, 0])
    metrics = compute_metrics(y, one_hot_probs(list(y)), NAMES)
    assert metrics["accuracy"] == 1.0 and metrics["macro_f1"] == 1.0
