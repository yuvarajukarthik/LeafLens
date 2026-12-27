"""Care tips for each species, stored in an editable JSON file.

New species get an empty placeholder entry so nothing is ever invented.
Fill in the blanks in data/plant_info.json and set "verified": true.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FIELDS = ("scientific_name", "watering", "sunlight", "notes")


def pretty_name(label: str) -> str:
    """Turn a folder name like 'money_plant' into 'Money Plant'."""
    words = label.replace("_", " ").replace("-", " ").split()
    return " ".join(word[:1].upper() + word[1:] for word in words) or label


def placeholder(label: str) -> dict[str, Any]:
    """An empty, clearly unverified entry for a new species."""
    return {"display_name": pretty_name(label), **{f: "" for f in FIELDS}, "verified": False}


def load_plant_info(path: Path) -> dict[str, dict[str, Any]]:
    """Read plant_info.json. Returns {} if the file is missing or broken."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return {key: value for key, value in data.items() if not key.startswith("_")}


def get_info(info: dict[str, dict[str, Any]], label: str) -> dict[str, Any]:
    """Info for one species, falling back to a placeholder."""
    entry = {**placeholder(label), **info.get(label, {})}
    entry["label"] = label
    return entry


def sync_plant_info(path: Path, class_names: list[str]) -> list[str]:
    """Add placeholder entries for any species missing from the file.

    Existing entries are never changed. Returns the labels that were added.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    data.setdefault(
        "_how_to_edit",
        "One entry per species folder name. Fill in the empty fields and set "
        '"verified": true once checked. The app shows unverified tips with a warning.',
    )
    added = [label for label in class_names if label not in data]
    for label in added:
        data[label] = placeholder(label)
    if added or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return added
