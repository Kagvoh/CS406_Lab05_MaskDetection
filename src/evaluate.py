"""Model evaluation module and CLI for the held-out Test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_paths
from src.model import load_trained
from src.utils.paths import data_yaml_path


def evaluate(
    cfg: dict[str, Any],
    weights: str | Path,
) -> dict[str, Any]:
    """Evaluate a trained checkpoint on the `test` split and save metrics/plots."""
    data_yaml = data_yaml_path(cfg)
    model = load_trained(weights)

    test_cfg = cfg.get("test") or cfg.get("eval", {})
    train_cfg = cfg.get("train", {})
    save_dir = Path(test_cfg.get("save_dir", "outputs"))
    save_dir.mkdir(parents=True, exist_ok=True)

    eval_project = save_dir / "ultralytics_eval"
    eval_name = "eval_test"

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(test_cfg.get("imgsz", train_cfg.get("imgsz", 640))),
        batch=int(test_cfg.get("batch", train_cfg.get("batch", 16))),
        conf=float(test_cfg.get("conf", 0.25)),
        iou=float(test_cfg.get("iou", 0.50)),
        device=test_cfg.get("device", train_cfg.get("device", 0)),
        project=str(eval_project),
        name=eval_name,
        exist_ok=True,
        plots=True,
    )

    class_names = list(cfg["data"]["class_names"])
    box = metrics.box
    per_class_ap50: dict[str, float] = {}
    per_class_ap50_95: dict[str, float] = {}

    ap50_arr = getattr(box, "ap50", None)
    ap_arr = getattr(box, "ap", None)
    for idx, cls_name in enumerate(class_names):
        if ap50_arr is not None and idx < len(ap50_arr):
            per_class_ap50[cls_name] = float(ap50_arr[idx])
        if ap_arr is not None and idx < len(ap_arr):
            per_class_ap50_95[cls_name] = float(ap_arr[idx])

    summary: dict[str, Any] = {
        "split": "test",
        "weights": str(weights),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_AP50": per_class_ap50,
        "per_class_AP50_95": per_class_ap50_95,
    }

    metrics_path = save_dir / "metrics_test.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO11 model on the Test split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained checkpoint (best.pt).")
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    results = evaluate(cfg, args.weights)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
