"""Shared path helpers for Mask Wearing Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def data_yaml_path(cfg: dict[str, Any]) -> Path:
    """Return the path to the generated YOLO `data.yaml` file."""
    return Path(cfg["data"]["out_dir"]) / "data.yaml"
