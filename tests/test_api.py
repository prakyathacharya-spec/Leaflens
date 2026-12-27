"""API behaviour: T1-T5 (prediction, threshold, errors, 'not sure', top-3 order)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import get_config
from src.models.predictor import DemoPredictor, Guess, is_confident, rank_top_k
from tests.conftest import FakePredictor, blank_photo, encode, leaf_photo, wall_photo

SPECIES = ["rose", "hibiscus", "jasmine", "marigold", "croton"]
THRESHOLD = float(get_config()["api"]["confidence_threshold"])  # from configs/config.yaml


def probs_with_top(top: float) -> list[float]:
    """Five scores summing to 1, with `top` for the first species and the rest shared."""
    return [top] + [(1 - top) / 4] * 4


def post_image(client, data: bytes, name: str = "photo.jpg", mime: str = "image/jpeg"):
    return client.post("/predict", files={"file": (name, data, mime)})


# ------------------------------------------------------------------ T1 --
def test_t1_clear_plant_photo_returns_species_and_score(api_client):
    client = api_client(FakePredictor(SPECIES, [0.03, 0.88, 0.04, 0.03, 0.02]))
    body = post_image(client, encode(leaf_photo())).json()
    assert body["status"] == "ok"
    assert body["species"]["label"] == "hibiscus"
    assert body["species"]["confidence"] == pytest.approx(0.88, abs=1e-4)
    assert body["info"]["label"] == "hibiscus"
    assert "watering" in body["info"]


def test_t1_demo_mode_plant_photo_is_identified_and_flagged(api_client):
    client = api_client(DemoPredictor(SPECIES))
    body = post_image(client, encode(leaf_photo(), ".png"), "leaf.png", "image/png").json()
    assert body["status"] == "ok"
    assert body["species"]["label"] in SPECIES
    assert 0 < body["species"]["confidence"] <= 1
    assert body["demo"] is True


# ------------------------------------------------------------------ T2 --
def test_t2_score_exactly_at_threshold_is_kept(api_client):
    # The threshold comes from configs/config.yaml (api.confidence_threshold).
    client = api_client(FakePredictor(SPECIES, probs_with_top(THRESHOLD)))
    body = post_image(client, encode(leaf_photo())).json()
    assert body["threshold"] == pytest.approx(THRESHOLD)
    assert body["status"] == "ok"
    assert body["species"]["label"] == "rose"


def test_t2_score_just_below_threshold_is_not_kept(api_client):
    client = api_client(FakePredictor(SPECIES, probs_with_top(THRESHOLD - 0.001)))
    assert post_image(client, encode(leaf_photo())).json()["status"] == "not_sure"


def test_t2_threshold_rule_unit():
    assert is_confident(Guess("a", THRESHOLD), THRESHOLD)
    assert not is_confident(Guess("a", THRESHOLD - 0.0001), THRESHOLD)


# ------------------------------------------------------------------ T3 --
@pytest.mark.parametrize(
    "data, name, mime",
    [
        (b"this is not an image at all", "fake.jpg", "image/jpeg"),
        (bytes(np.random.default_rng(1).integers(0, 256, 4000, dtype=np.uint8)), "noise.png", "image/png"),
        (b"%PDF-1.4 a pdf file", "document.pdf", "application/pdf"),
        (b"", "empty.jpg", "image/jpeg"),
    ],
)
def test_t3_corrupt_file_gives_clear_error(api_client, data, name, mime):
    client = api_client(FakePredictor(SPECIES, [0.9, 0.05, 0.03, 0.01, 0.01]))
    response = post_image(client, data, name, mime)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert isinstance(detail, str) and len(detail) > 10
    assert "image" in detail.lower() or "empty" in detail.lower()


def test_t3_missing_file_field_is_rejected(api_client):
    client = api_client(FakePredictor(SPECIES, [0.9, 0.05, 0.03, 0.01, 0.01]))
    assert client.post("/predict").status_code == 422


# ------------------------------------------------------------------ T4 --
def test_t4_no_plant_returns_not_sure(api_client):
    # A model that sees no plant spreads its scores out; the top is below the threshold.
    client = api_client(FakePredictor(SPECIES, [0.22, 0.21, 0.20, 0.19, 0.18]))
    body = post_image(client, encode(wall_photo())).json()
    assert body["status"] == "not_sure"
    assert body["species"] is None
    assert "not sure" in body["message"].lower()
    assert len(body["guesses"]) == 3  # closest guesses are still shown


def test_t4_demo_blank_wall_returns_not_sure(api_client):
    client = api_client(DemoPredictor(SPECIES + ["rose_2", "lily", "fern"]))
    body = post_image(client, encode(blank_photo())).json()
    assert body["status"] == "not_sure"


def test_t4_blank_black_photo_is_not_sure_even_if_model_is_confident(api_client):
    # Even if the model wrongly scores a black frame highly, the app must not guess.
    client = api_client(FakePredictor(SPECIES, [0.9, 0.04, 0.03, 0.02, 0.01]))
    body = post_image(client, encode(np.zeros((300, 300, 3), np.uint8))).json()
    assert body["status"] == "not_sure"
    assert "blank" in body["message"].lower() or "dark" in body["message"].lower()


# ------------------------------------------------------------------ T5 --
def test_t5_api_returns_top3_in_order(api_client):
    labels = ["zinnia", "aster", "money_plant", "begonia", "croton"]  # deliberately not sorted
    probs = [0.10, 0.05, 0.60, 0.20, 0.05]
    client = api_client(FakePredictor(labels, probs))
    guesses = post_image(client, encode(leaf_photo())).json()["guesses"]
    assert [g["label"] for g in guesses] == ["money_plant", "begonia", "zinnia"]
    scores = [g["confidence"] for g in guesses]
    assert scores == sorted(scores, reverse=True)


def test_t5_rank_uses_label_order_and_rejects_mismatch():
    top = rank_top_k(np.array([0.1, 0.7, 0.2]), ["a", "b", "c"], 3)
    assert [g.label for g in top] == ["b", "c", "a"]
    with pytest.raises(ValueError):
        rank_top_k(np.array([0.5, 0.5]), ["a", "b", "c"], 3)


# ------------------------------------------------------------ others --
def test_health_classes_and_metrics_endpoints(api_client):
    client = api_client(DemoPredictor(SPECIES))
    health = client.get("/health").json()
    assert health["demo_mode"] is True and health["num_classes"] == len(SPECIES)
    classes = client.get("/classes").json()
    assert [s["label"] for s in classes["species"]] == SPECIES
    metrics = client.get("/metrics").json()
    assert metrics["available"] is True
