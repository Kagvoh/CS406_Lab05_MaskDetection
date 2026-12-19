"""Visualization helpers: bounding box drawing and sample prediction grid."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from src.model import load_trained

# Màu vẽ bounding box theo lớp (RGB)
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "with_mask": (34, 197, 94),       # Xanh lá
    "without_mask": (239, 68, 68),    # Đỏ
}
DEFAULT_COLOR_RGB = (245, 158, 11)    # Vàng cam


def draw_detections(
    image_rgb: np.ndarray,
    boxes_xyxy: np.ndarray,
    classes: list[str],
    confs: np.ndarray,
) -> np.ndarray:
    """Vẽ bounding box màu xanh (with_mask) / đỏ (without_mask) lên ảnh RGB."""
    import cv2

    annotated = image_rgb.copy()
    h, w = annotated.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.45, min(h, w) / 900.0)

    for (x1, y1, x2, y2), cls_name, conf in zip(boxes_xyxy, classes, confs):
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        color = CLASS_COLORS_RGB.get(cls_name, DEFAULT_COLOR_RGB)

        cv2.rectangle(annotated, p1, p2, color, thickness)

        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        y_top = max(0, p1[1] - th - baseline - 6)
        cv2.rectangle(
            annotated,
            (p1[0], y_top),
            (min(w, p1[0] + tw + 6), p1[1]),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (p1[0] + 3, max(th + 2, p1[1] - baseline - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return annotated


def predict_samples(
    cfg: dict[str, Any],
    weights: str | Path,
    source: str | Path | None = None,
    n: int | None = None,
) -> tuple[Path, Path | None]:
    """Run inference on sample test images, save annotated images and a visual grid."""
    import sys
    import cv2
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ecfg = cfg.get("test") or cfg.get("eval", {})
    tcfg = cfg.get("train", {})
    save_dir = Path(ecfg.get("save_dir", "outputs"))
    pred_dir = save_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    src_dir = Path(source) if source else (Path(cfg["data"]["out_dir"]) / "images" / "test")
    image_paths = sorted(
        p for p in src_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    )
    limit = n if n is not None else int(ecfg.get("num_sample_predictions", 12))
    sample_paths = image_paths[:limit]

    if not sample_paths:
        return pred_dir, None

    model = load_trained(weights)
    results = model.predict(
        source=[str(p) for p in sample_paths],
        imgsz=int(tcfg.get("imgsz", 640)),
        conf=float(ecfg.get("conf", 0.25)),
        iou=float(ecfg.get("predict_iou", 0.70)),
        device=tcfg.get("device", 0),
        verbose=False,
    )

    saved_images: list[Path] = []
    for img_path, res in zip(sample_paths, results):
        plotted = res.plot()  # BGR numpy array
        out_img = pred_dir / img_path.name
        cv2.imwrite(str(out_img), plotted)
        saved_images.append(out_img)

    # Create a grid image for report / notebook preview
    cols = min(4, len(saved_images))
    rows = math.ceil(len(saved_images) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows))
    if rows == 1 and cols == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes.flat)

    for idx, ax in enumerate(axes_list):
        ax.axis("off")
        if idx < len(saved_images):
            bgr = cv2.imread(str(saved_images[idx]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(saved_images[idx].name, fontsize=9)

    plt.tight_layout()
    grid_path = save_dir / "pred_grid.png"
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)

    return pred_dir, grid_path
