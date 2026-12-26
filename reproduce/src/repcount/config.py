"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and resolve every entry under ``paths`` against the repo root."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (REPO_ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg


def load_repnet_config(path: str | Path) -> dict[str, Any]:
    """Load a RepNet/streaming config merged over the config named in its ``paths.base_config``."""
    cfg = load_config(path)
    base = load_config(cfg["paths"]["base_config"])
    return {**base, **cfg, "paths": {**base["paths"], **cfg["paths"]}}
