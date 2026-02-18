"""Configuration loading and directory setup."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} must be a YAML mapping")
    return config


def ensure_project_dirs(config: dict[str, Any]) -> None:
    artifacts = config["artifacts"]
    Path(config["data"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
    Path(artifacts["model_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["experiment"]["output_dir"]).mkdir(parents=True, exist_ok=True)
