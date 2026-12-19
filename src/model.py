"""Model factory for Mask Wearing Detection using YOLO11 (Ultralytics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Các phiên bản YOLO11 (Ultralytics) cho bài toán phát hiện đeo khẩu trang
MODEL_ZOO: dict[str, dict[str, str]] = {
    "yolo11s.pt": {
        "family": "YOLO11 Small (Khuyến nghị mặc định)",
        "pros": "C3k2 + C2PSA attention giúp phát hiện tốt khuôn mặt nhỏ/xa, nhẹ và nhanh trên Kaggle T4/P100.",
        "use_case": "Cân bằng tốt nhất giữa độ chính xác (mAP) và tốc độ inference real-time.",
    },
    "yolo11n.pt": {
        "family": "YOLO11 Nano",
        "pros": "Siêu nhẹ (~2.6M params), train rất nhanh, chạy mượt trên CPU/web demo.",
        "use_case": "Baseline nhẹ hoặc triển khai trên máy cấu hình thấp.",
    },
    "yolo11m.pt": {
        "family": "YOLO11 Medium",
        "pros": "Độ chính xác cao hơn yolo11s trên ảnh đông người và nhiều khuôn mặt nhỏ.",
        "use_case": "Khi ưu tiên mAP tối đa trên GPU Kaggle.",
    },
}


def build_model(cfg: dict[str, Any], weights: str | Path | None = None) -> Any:
    """Build an Ultralytics YOLO11 model based on config.

    Imports `ultralytics` lazily so pure-Python modules work without torch installed.
    """
    from ultralytics import YOLO

    model_cfg = cfg.get("model", {})
    weight_path = str(weights or model_cfg.get("weights", "yolo11s.pt"))
    return YOLO(weight_path)


def load_trained(weights_path: str | Path) -> Any:
    """Load a trained YOLO11 checkpoint (.pt) for evaluation or inference."""
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    from ultralytics import YOLO

    return YOLO(str(path))
