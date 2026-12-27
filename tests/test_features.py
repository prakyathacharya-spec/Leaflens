"""Heatmap, iPhone photos and the plant details shown in the app."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from src.config import PROJECT_ROOT
from src.data.import_zip import import_zip
from src.data.preprocess import InvalidImageError, decode_image
from src.models.predictor import BothPredictor, to_heatmap
from tests.conftest import FakePredictor, encode, leaf_photo

SPECIES = ["rose", "hibiscus"]


class ExplainingPredictor(FakePredictor):
    def explain(self, image_rgb, class_index):
        return np.full((2, 3), class_index, dtype=np.float32)


def heic_bytes(image: np.ndarray) -> bytes:
    pillow_heif = pytest.importorskip("pillow_heif")
    buffer = io.BytesIO()
    height, width = image.shape[:2]
    pillow_heif.from_bytes("RGB", (width, height), image.tobytes()).save(buffer, quality=90)
    return buffer.getvalue()


def test_heatmap_is_highest_where_the_evidence_is():
    features = np.zeros((4, 4, 2), dtype=np.float32)
    features[1, 2, 0] = 5.0  # evidence for the species
    features[3, 3, 1] = 9.0  # evidence against it
    heat = to_heatmap(features, np.array([1.0, -1.0]))
    assert heat[1, 2] == 1.0 and heat[3, 3] == 0.0


def test_explain_returns_the_grid_for_the_asked_species(api_client):
    client = api_client(ExplainingPredictor(SPECIES, [0.1, 0.9]))
    files = {"file": ("a.jpg", encode(leaf_photo()), "image/jpeg")}
    body = client.post("/explain", files=files, data={"label": "hibiscus"}).json()
    assert body["available"] is True and body["label"] == "hibiscus"
    assert body["heatmap"] == [[1.0] * 3] * 2
    assert client.post("/explain", files=files, data={"label": "dragon"}).status_code == 404


def test_explain_without_a_trained_model_says_so(api_client):
    client = api_client(FakePredictor(SPECIES, [0.1, 0.9]))
    files = {"file": ("a.jpg", encode(leaf_photo()), "image/jpeg")}
    assert client.post("/explain", files=files, data={"label": "rose"}).json()["available"] is False


def test_iphone_photo_can_be_identified_and_converted(api_client):
    client = api_client(FakePredictor(SPECIES, [0.1, 0.9]))
    files = {"file": ("plant.heic", heic_bytes(leaf_photo()), "image/heic")}
    assert client.post("/predict", files=files).json()["species"]["label"] == "hibiscus"
    converted = client.post("/to-jpg", files=files)
    assert converted.headers["content-type"] == "image/jpeg"
    assert decode_image(converted.content).shape == (320, 320, 3)


def test_broken_iphone_photo_gives_a_friendly_error():
    with pytest.raises(InvalidImageError, match="HEIC"):
        decode_image(b"\x00\x00\x00\x18ftypheic" + b"junk" * 20)


def test_import_skips_photos_that_are_already_there(tmp_path):
    photo, other = encode(leaf_photo()), encode(leaf_photo(200))
    raw = tmp_path / "raw"
    (raw / "rose").mkdir(parents=True)
    (raw / "rose" / "old.jpg").write_bytes(photo)
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Plants/train/Rose/same_photo.jpg", photo)
        z.writestr("Plants/train/Rose/new.jpg", other)
        z.writestr("Plants/test/Rose/new_again.jpg", other)
        z.writestr("Plants/test/Gold croton/IMG_1.HEIC", heic_bytes(leaf_photo()))
    assert import_zip(archive, raw, {".jpg"}) == {"rose": 1, "gold_croton": 1}
    assert (raw / "gold_croton" / "test_IMG_1.jpg").exists()


def test_every_dataset_species_has_complete_checked_details():
    names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text())
    info = json.loads((PROJECT_ROOT / "data" / "plant_info.json").read_text(encoding="utf-8"))
    for name in names:
        entry = info[name]
        assert entry["verified"] and entry["watering"] and entry["sunlight"], name
        assert sum(part["percent"] for part in entry["grow"]["soil"]) == 100, name
        assert all(entry["grow"][key] for key in ("fertilizer", "pests", "treatment")), name
        assert entry["oxygen"]["level"] in {"lower", "medium", "higher"}, name
        for who in ("pets", "children"):
            assert entry["safety"][who]["level"] in {"safe", "caution", "toxic", "unknown"}, name
            assert entry["safety"][who]["text"], name
        assert all(entry[key]["sources"] for key in ("safety", "oxygen", "grow")), name


def test_both_models_are_averaged_and_disagreement_lowers_the_score():
    sure = FakePredictor(SPECIES, [0.9, 0.1])
    opposite = FakePredictor(SPECIES, [0.2, 0.8])
    probs = BothPredictor([sure, opposite]).predict_probs(leaf_photo())
    np.testing.assert_allclose(probs, [0.55, 0.45], atol=1e-6)
