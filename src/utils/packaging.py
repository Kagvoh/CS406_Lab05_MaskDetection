"""Result packaging helper for archiving checkpoints, metrics, plots, and configs."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml


def package_results(
    cfg: dict[str, Any],
    run_dir: str | Path,
    zip_path: str | Path,
) -> Path:
    """Collect checkpoints, training curves, metrics, predictions, and configs into a zip archive."""
    run_dir = Path(run_dir)
    test_cfg = cfg.get("test") or cfg.get("eval", {})
    save_dir = Path(test_cfg.get("save_dir", "outputs"))
    save_dir.mkdir(parents=True, exist_ok=True)

    # Copy checkpoints into outputs/checkpoints/
    weights_dst = save_dir / "checkpoints"
    weights_dst.mkdir(parents=True, exist_ok=True)
    for wname in ("best.pt", "last.pt"):
        src_w = run_dir / "weights" / wname
        if src_w.exists():
            shutil.copy2(src_w, weights_dst / wname)

    train_plots_dst = save_dir / "train_artifacts"
    train_plots_dst.mkdir(parents=True, exist_ok=True)
    if run_dir.exists():
        for pattern in ("*.png", "*.jpg", "results.csv", "args.yaml"):
            for fpath in run_dir.glob(pattern):
                shutil.copy2(fpath, train_plots_dst / fpath.name)

    # Copy data.yaml, split_stats.json, and resolved config (skip duplicate split_stats.csv)
    out_data_dir = Path(cfg["data"]["out_dir"])
    for fname in ("data.yaml", "split_stats.json"):
        src_f = out_data_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, save_dir / fname)

    # Remove stale standalone-val or duplicate plot directories before archiving
    for stale_file in ("metrics_val.json", "split_stats.csv"):
        p = save_dir / stale_file
        if p.exists():
            p.unlink()
    for stale_dir in (
        save_dir / "plots_val",
        save_dir / "plots_test",
        save_dir / "ultralytics_eval" / "eval_val",
    ):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)

    with (save_dir / "config_used.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    base_name = str(zip_path.with_suffix("")) if zip_path.suffix == ".zip" else str(zip_path)
    archive_file = shutil.make_archive(base_name, "zip", root_dir=str(save_dir))
    return Path(archive_file)
