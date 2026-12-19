"""Model training module and CLI for Mask Wearing Detection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_paths
from src.model import build_model
from src.utils.paths import data_yaml_path


def train(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Train YOLO11 model using parameters from `cfg`.

    Returns:
        (best_weights_path, run_dir)
    """
    data_yaml = data_yaml_path(cfg)
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} not found. Run data preprocessing first."
        )

    model = build_model(cfg)
    tcfg = cfg["train"]

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(tcfg.get("epochs", 100)),
        "imgsz": int(tcfg.get("imgsz", 640)),
        "batch": int(tcfg.get("batch", 16)),
        "patience": int(tcfg.get("patience", 20)),
        "optimizer": tcfg.get("optimizer", "auto"),
        "lr0": float(tcfg.get("lr0", 0.01)),
        "cos_lr": bool(tcfg.get("cos_lr", True)),
        "workers": int(tcfg.get("workers", 2)),
        "device": tcfg.get("device", 0),
        "project": str(tcfg.get("project", "runs")),
        "name": str(tcfg.get("name", "mask_yolo11s")),
        "exist_ok": bool(tcfg.get("exist_ok", True)),
        "amp": bool(tcfg.get("amp", True)),
        "mosaic": float(tcfg.get("mosaic", 1.0)),
        "fliplr": float(tcfg.get("fliplr", 0.5)),
        "hsv_h": float(tcfg.get("hsv_h", 0.015)),
        "hsv_s": float(tcfg.get("hsv_s", 0.7)),
        "hsv_v": float(tcfg.get("hsv_v", 0.4)),
        "close_mosaic": int(tcfg.get("close_mosaic", 10)),
        "seed": int(tcfg.get("seed", 42)),
    }

    results = model.train(**train_kwargs)
    run_dir = Path(
        getattr(results, "save_dir", Path(train_kwargs["project"]) / train_kwargs["name"])
    )
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"
    return best_pt, run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mask Wearing Detection model.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--weights", type=str, default=None, help="Override pretrained model weights (e.g. yolo11s.pt).")
    args = parser.parse_args()

    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides["train"] = {"epochs": args.epochs}
    if args.weights is not None:
        overrides["model"] = {"weights": args.weights}

    cfg = resolve_paths(load_config(args.config, overrides=overrides or None))
    best_pt, run_dir = train(cfg)
    print(f"Training complete. Best weights: {best_pt} (run_dir={run_dir})")


if __name__ == "__main__":
    main()
