"""Load configs/config.yaml and turn relative paths into absolute ones."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Paths:
    """Absolute paths used across the project."""

    raw_dir: Path
    processed_dir: Path
    cache_dir: Path
    plant_info: Path
    models_dir: Path
    reports_dir: Path
    experiments_db: Path

    @property
    def class_names(self) -> Path:
        """Label order written by prepare_data."""
        return self.processed_dir / "class_names.json"

    @property
    def model_class_names(self) -> Path:
        """Label order the trained model was built with (copied at train time)."""
        return self.models_dir / "class_names.json"


def _resolve(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config. `LEAFLENS_CONFIG` env var overrides the default file."""
    config_path = Path(path or os.environ.get("LEAFLENS_CONFIG", DEFAULT_CONFIG))
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = Path(config.get("project_root", PROJECT_ROOT))
    config["_paths"] = Paths(
        **{key: _resolve(value, root) for key, value in config["paths"].items()}
    )
    return config


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    """Cached config for code that runs many times (e.g. the API)."""
    return load_config()


def relative_to_project(path: str | Path) -> str:
    """Show a path relative to the project folder (portable; hides your user folder)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def get_paths(config: dict[str, Any] | None = None) -> Paths:
    """Shortcut for the resolved paths of a config."""
    return (config or get_config())["_paths"]
