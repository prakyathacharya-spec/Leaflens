"""Every plant the app knows needs its own valid colour."""

import json
import re

from src.config import PROJECT_ROOT


def test_every_species_has_its_own_colour() -> None:
    labels = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text())
    info = json.loads((PROJECT_ROOT / "data" / "plant_info.json").read_text())
    colours = [info[label].get("color", "") for label in labels]
    assert all(re.fullmatch(r"#[0-9a-f]{6}", colour) for colour in colours)
    assert len(set(colours)) == len(colours)
