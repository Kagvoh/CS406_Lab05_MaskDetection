"""Data preprocessing: Pascal VOC XML -> YOLO format, stratified split, and dataset statistics."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config import load_config, resolve_paths


def parse_voc(
    xml_path: str | Path,
    class_map: dict[str, str],
) -> tuple[str, int, int, list[tuple[str, float, float, float, float]]]:
    """Parse a Pascal VOC XML annotation file.

    Returns:
        (filename, width, height, boxes) where each box is
        (mapped_class_name, xmin, ymin, xmax, ymax) clipped to image bounds.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename_el = root.find("filename")
    filename = filename_el.text.strip() if filename_el is not None and filename_el.text else ""

    size_el = root.find("size")
    if size_el is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = int(float(size_el.findtext("width", "0")))
    height = int(float(size_el.findtext("height", "0")))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size ({width}x{height}) in {xml_path}")

    boxes: list[tuple[str, float, float, float, float]] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        if raw_name not in class_map:
            continue
        mapped_name = class_map[raw_name]

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))

        # Clip to image boundaries
        xmin = max(0.0, min(xmin, float(width)))
        ymin = max(0.0, min(ymin, float(height)))
        xmax = max(0.0, min(xmax, float(width)))
        ymax = max(0.0, min(ymax, float(height)))

        # Drop degenerate boxes
        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append((mapped_name, xmin, ymin, xmax, ymax))

    return filename, width, height, boxes


def voc_to_yolo(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert (xmin, ymin, xmax, ymax) to normalized YOLO (cx, cy, bw, bh)."""
    xmin, ymin, xmax, ymax = box
    cx = ((xmin + xmax) / 2.0) / width
    cy = ((ymin + ymax) / 2.0) / height
    bw = (xmax - xmin) / width
    bh = (ymax - ymin) / height
    return (
        max(0.0, min(1.0, cx)),
        max(0.0, min(1.0, cy)),
        max(0.0, min(1.0, bw)),
        max(0.0, min(1.0, bh)),
    )


def split_dataset(
    stems: list[str],
    ratios: dict[str, float],
    seed: int = 42,
    labels: list[int] | None = None,
) -> dict[str, list[str]]:
    """Split sample stems into train/val/test with optional stratification."""
    train_r = float(ratios.get("train", 0.7))
    val_r = float(ratios.get("val", 0.15))
    test_r = float(ratios.get("test", 0.15))
    total_r = train_r + val_r + test_r
    if abs(total_r - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_r}")

    try:
        from sklearn.model_selection import train_test_split

        strat = labels if labels is not None and len(set(labels)) > 1 else None
        train_stems, temp_stems, _, temp_labels = train_test_split(
            stems,
            labels if labels is not None else [0] * len(stems),
            test_size=(val_r + test_r),
            random_state=seed,
            stratify=strat,
        )

        if test_r == 0:
            val_stems, test_stems = temp_stems, []
        elif val_r == 0:
            val_stems, test_stems = [], temp_stems
        else:
            test_fraction = test_r / (val_r + test_r)
            strat_temp = (
                temp_labels
                if labels is not None and len(set(temp_labels)) > 1
                else None
            )
            val_stems, test_stems = train_test_split(
                temp_stems,
                test_size=test_fraction,
                random_state=seed,
                stratify=strat_temp,
            )
    except Exception:
        rng = random.Random(seed)
        shuffled = list(stems)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * train_r))
        n_val = int(round(n * val_r))
        train_stems = shuffled[:n_train]
        val_stems = shuffled[n_train : n_train + n_val]
        test_stems = shuffled[n_train + n_val :]

    return {
        "train": sorted(train_stems),
        "val": sorted(val_stems),
        "test": sorted(test_stems),
    }


def _find_image_for_xml(images_dir: Path, filename: str, stem: str) -> Path:
    """Locate the matching image file by XML filename or stem."""
    if filename:
        candidate = images_dir / filename
        if candidate.exists():
            return candidate
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Image not found for stem='{stem}' (xml filename='{filename}') in {images_dir}"
    )


def build_yolo_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert raw Pascal VOC dataset into YOLO directory layout and data.yaml."""
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    images_dir = raw_dir / data_cfg.get("images_subdir", "images")
    ann_dir = raw_dir / data_cfg.get("ann_subdir", "annotations")
    out_dir = Path(data_cfg["out_dir"]).resolve()
    overwrite = bool(data_cfg.get("overwrite", True))
    seed = int(data_cfg.get("seed", 42))
    class_names: list[str] = list(data_cfg["class_names"])
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    class_map: dict[str, str] = dict(data_cfg["class_map"])

    if not images_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(
            f"Expected images_dir={images_dir} and ann_dir={ann_dir} to exist."
        )

    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotation files found in {ann_dir}")

    # Parse all annotations first
    records: dict[str, dict[str, Any]] = {}
    stems: list[str] = []
    strat_labels: list[int] = []

    for xml_path in xml_files:
        stem = xml_path.stem
        filename, w, h, boxes = parse_voc(xml_path, class_map)
        img_path = _find_image_for_xml(images_dir, filename, stem)
        records[stem] = {
            "img_path": img_path,
            "width": w,
            "height": h,
            "boxes": boxes,
        }
        stems.append(stem)
        # Stratify by whether the image contains any `without_mask` instance
        has_without_mask = int(any(cls == "without_mask" for cls, *_ in boxes))
        strat_labels.append(has_without_mask)

    splits = split_dataset(
        stems=stems,
        ratios=data_cfg["split"],
        seed=seed,
        labels=strat_labels,
    )

    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)

    for split_name in ("train", "val", "test"):
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "total_images": len(stems),
        "class_names": class_names,
        "class_map": class_map,
        "splits": {},
        "total_boxes": Counter(),
    }

    rows: list[dict[str, Any]] = []

    for split_name, split_stems in splits.items():
        box_counter: Counter[str] = Counter()
        for stem in split_stems:
            rec = records[stem]
            src_img: Path = rec["img_path"]
            dst_img = out_dir / "images" / split_name / src_img.name
            shutil.copy2(src_img, dst_img)

            label_lines: list[str] = []
            for cls_name, xmin, ymin, xmax, ymax in rec["boxes"]:
                cls_id = class_to_id[cls_name]
                cx, cy, bw, bh = voc_to_yolo(
                    (xmin, ymin, xmax, ymax), rec["width"], rec["height"]
                )
                label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                box_counter[cls_name] += 1
                stats["total_boxes"][cls_name] += 1

            dst_label = out_dir / "labels" / split_name / f"{src_img.stem}.txt"
            dst_label.write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )

        split_info = {
            "num_images": len(split_stems),
            "num_boxes": int(sum(box_counter.values())),
            "boxes_per_class": {c: int(box_counter.get(c, 0)) for c in class_names},
        }
        stats["splits"][split_name] = split_info
        rows.append(
            {
                "split": split_name,
                "num_images": split_info["num_images"],
                "num_boxes": split_info["num_boxes"],
                **{f"boxes_{c}": split_info["boxes_per_class"][c] for c in class_names},
            }
        )

    stats["total_boxes"] = {
        c: int(stats["total_boxes"].get(c, 0)) for c in class_names
    }
    stats["grand_total_boxes"] = int(sum(stats["total_boxes"].values()))

    # Write YOLO data.yaml
    data_yaml = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    data_yaml_path = out_dir / "data.yaml"
    with data_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    # Save split statistics
    with (out_dir / "split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    pd.DataFrame(rows).to_csv(out_dir / "split_stats.csv", index=False)

    return stats


def dataset_statistics(cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute per-bounding-box DataFrame (class, image size, box area) for EDA/report."""
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    ann_dir = raw_dir / data_cfg.get("ann_subdir", "annotations")
    class_map: dict[str, str] = dict(data_cfg["class_map"])

    records: list[dict[str, Any]] = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        filename, w, h, boxes = parse_voc(xml_path, class_map)
        img_area = float(w * h)
        for cls_name, xmin, ymin, xmax, ymax in boxes:
            bw = xmax - xmin
            bh = ymax - ymin
            box_area = bw * bh
            records.append(
                {
                    "filename": filename or xml_path.stem,
                    "class_name": cls_name,
                    "img_width": w,
                    "img_height": h,
                    "box_width": bw,
                    "box_height": bh,
                    "box_area": box_area,
                    "rel_area": box_area / img_area if img_area > 0 else 0.0,
                }
            )
    return pd.DataFrame(records)


def plot_statistics(
    df: pd.DataFrame,
    save_path: str | Path,
    split_stats: dict[str, Any] | None = None,
) -> Path:
    """Plot class distribution and relative bounding box area histogram, saving to PNG."""
    import sys
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    ncols = 3 if split_stats else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.5))

    # 1. Class distribution
    counts = df["class_name"].value_counts()
    colors = ["#2ecc71" if c == "with_mask" else "#e74c3c" for c in counts.index]
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.85)
    axes[0].set_title("Class Distribution (Bounding Boxes)")
    axes[0].set_ylabel("Count")
    for idx, val in enumerate(counts.values):
        axes[0].text(idx, val + max(counts.values) * 0.015, str(val), ha="center", fontweight="bold")

    # 2. Relative box area distribution
    axes[1].hist(df["rel_area"] * 100.0, bins=40, color="#3498db", edgecolor="black", alpha=0.8)
    axes[1].set_title("Relative Box Area (% of Image Area)")
    axes[1].set_xlabel("Box Area (%)")
    axes[1].set_ylabel("Frequency")

    # 3. Split distribution (optional)
    if split_stats and "splits" in split_stats:
        split_names = list(split_stats["splits"].keys())
        img_counts = [split_stats["splits"][s]["num_images"] for s in split_names]
        axes[2].bar(split_names, img_counts, color=["#1abc9c", "#f39c12", "#9b59b6"], edgecolor="black", alpha=0.85)
        axes[2].set_title("Images per Split")
        axes[2].set_ylabel("Images")
        for idx, val in enumerate(img_counts):
            axes[2].text(idx, val + max(img_counts) * 0.015, str(val), ha="center", fontweight="bold")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset from Pascal VOC XMLs.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--plot", action="store_true", help="Also generate dataset statistics plot.")
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    stats = build_yolo_dataset(cfg)

    print("=== Dataset Preparation Complete ===")
    print(f"Total images      : {stats['total_images']}")
    print(f"Grand total boxes : {stats['grand_total_boxes']}")
    print(f"Boxes per class   : {stats['total_boxes']}")
    for split_name, info in stats["splits"].items():
        print(
            f"  [{split_name:5s}] images={info['num_images']:3d} | "
            f"boxes={info['num_boxes']:4d} | {info['boxes_per_class']}"
        )

    if args.plot:
        df = dataset_statistics(cfg)
        test_cfg = cfg.get("test") or cfg.get("eval", {})
        out_plot = Path(test_cfg.get("save_dir", "outputs")) / "dataset_stats.png"
        plot_statistics(df, out_plot, split_stats=stats)
        print(f"Saved statistics plot to: {out_plot}")


if __name__ == "__main__":
    main()
