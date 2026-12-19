"""Configuration loader and path resolution utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml


def deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge `overrides` into a copy of `base`."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load YAML config from `path` and optionally apply nested `overrides`."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if overrides:
        cfg = deep_merge(cfg, overrides)

    return cfg


def resolve_paths(cfg: dict[str, Any], root: str | Path | None = None) -> dict[str, Any]:
    """Resolve relative directory paths in config against `root` (defaults to CWD)."""
    resolved = copy.deepcopy(cfg)
    base = Path(root).resolve() if root is not None else Path.cwd().resolve()

    def _resolve(p: str | Path) -> str:
        path = Path(p)
        if path.is_absolute():
            return str(path)
        return str((base / path).resolve())

    if "data" in resolved:
        for key in ("raw_dir", "out_dir"):
            if key in resolved["data"] and resolved["data"][key]:
                resolved["data"][key] = _resolve(resolved["data"][key])

    if "train" in resolved and resolved["train"].get("project"):
        resolved["train"]["project"] = _resolve(resolved["train"]["project"])

    for section in ("test", "eval"):
        if section in resolved and resolved[section].get("save_dir"):
            resolved[section]["save_dir"] = _resolve(resolved[section]["save_dir"])

    return resolved
