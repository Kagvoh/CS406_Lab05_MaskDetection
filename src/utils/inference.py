"""Single-image inference helper used by the Streamlit demo app."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.utils.visualization import draw_detections


def run_inference_on_image(
    model: Any,
    image_rgb: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.70,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run model prediction on an RGB numpy image.

    Returns:
        (annotated_rgb, detections) where each detection dict has keys:
        `class_name`, `confidence`, `xmin`, `ymin`, `xmax`, `ymax`.
    """
    pil_img = Image.fromarray(image_rgb)
    results = model.predict(source=pil_img, conf=conf, iou=iou, verbose=False)
    res = results[0]

    names = res.names
    if res.boxes is None or len(res.boxes) == 0:
        return image_rgb.copy(), []

    xyxy = res.boxes.xyxy.cpu().numpy()
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()
    cls_names = [names[int(c)] for c in cls_ids]

    annotated = draw_detections(image_rgb, xyxy, cls_names, confs)
    detections: list[dict[str, Any]] = []
    for box, cls_name, score in zip(xyxy, cls_names, confs):
        detections.append(
            {
                "class_name": str(cls_name),
                "confidence": round(float(score), 4),
                "xmin": int(round(float(box[0]))),
                "ymin": int(round(float(box[1]))),
                "xmax": int(round(float(box[2]))),
                "ymax": int(round(float(box[3]))),
            }
        )
    return annotated, detections
