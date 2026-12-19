"""Streamlit Web Prototype for Mask Wearing Detection (Option nâng cao - Mục 5)."""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import run_inference_on_image


@st.cache_resource(show_spinner="Đang tải mô hình YOLO...")
def load_yolo_model(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def detections_to_df(detections: list[dict]) -> pd.DataFrame:
    if not detections:
        return pd.DataFrame(
            columns=["Lớp", "Độ tin cậy", "xmin", "ymin", "xmax", "ymax"]
        )
    return pd.DataFrame(
        [
            {
                "Lớp": d["class_name"],
                "Độ tin cậy": d["confidence"],
                "xmin": d["xmin"],
                "ymin": d["ymin"],
                "xmax": d["xmax"],
                "ymax": d["ymax"],
            }
            for d in detections
        ]
    )


def main() -> None:
    st.set_page_config(
        page_title="Mask Wearing Detection",
        page_icon="😷",
        layout="wide",
    )

    st.title("😷 Phát hiện đeo khẩu trang trong ảnh (Mask Wearing Detection)")
    st.caption(
        "Prototype demo (Mục 5 - Option nâng cao): Upload một hoặc nhiều ảnh để dò tìm người đeo khẩu trang "
        "(`with_mask` - màu xanh lá) và không đeo / đeo sai (`without_mask` - màu đỏ)."
    )

    # Sidebar cấu hình
    with st.sidebar:
        st.header("⚙️ Cấu hình mô hình")

        weight_source = st.radio(
            "Nguồn checkpoint (.pt)",
            options=["Đường dẫn cục bộ", "Upload file .pt"],
            index=0,
        )

        weights_path: str | None = None
        if weight_source == "Đường dẫn cục bộ":
            default_ckpt = str(Path("checkpoints") / "best.pt")
            input_path = st.text_input("Đường dẫn file weights (.pt)", value=default_ckpt)
            if input_path and Path(input_path).exists():
                weights_path = str(Path(input_path).resolve())
            else:
                st.warning(
                    f"Chưa tìm thấy `{input_path}`. Hãy tải `best.pt` từ Kaggle và đặt vào thư mục `checkpoints/`."
                )
        else:
            uploaded_pt = st.file_uploader("Chọn file checkpoint (.pt)", type=["pt"])
            if uploaded_pt is not None:
                tmp_dir = Path(tempfile.gettempdir()) / "mask_demo_weights"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_pt = tmp_dir / uploaded_pt.name
                tmp_pt.write_bytes(uploaded_pt.getvalue())
                weights_path = str(tmp_pt)
                st.success(f"Đã nạp: {uploaded_pt.name}")

        st.divider()
        conf_thres = st.slider("Ngưỡng Confidence (conf)", 0.05, 0.95, 0.25, 0.05)
        iou_thres = st.slider("Ngưỡng NMS IoU (iou)", 0.10, 0.95, 0.70, 0.05)

    # Khu vực upload ảnh
    uploaded_files = st.file_uploader(
        "Tải ảnh lên để phát hiện khẩu trang (hỗ trợ nhiều ảnh JPG / PNG)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )

    if not weights_path:
        st.info("👈 Vui lòng cung cấp file checkpoint `best.pt` ở thanh bên trái để bắt đầu dự đoán.")
        return

    try:
        model = load_yolo_model(weights_path)
    except Exception as exc:
        st.error(f"Không thể nạp mô hình từ `{weights_path}`: {exc}")
        return

    if not uploaded_files:
        st.info("📤 Hãy upload ít nhất một bức ảnh để xem kết quả dự đoán.")
        return

    for idx, up_file in enumerate(uploaded_files):
        st.divider()
        st.subheader(f"Ảnh {idx + 1}: {up_file.name}")

        pil_image = Image.open(up_file).convert("RGB")
        image_rgb = np.array(pil_image)

        with st.spinner("Đang dò tìm..."):
            annotated_rgb, detections = run_inference_on_image(
                model, image_rgb, conf=conf_thres, iou=iou_thres
            )
            det_df = detections_to_df(detections)

        # Thống kê số lượng theo từng lớp
        total_det = len(det_df)
        n_with = int((det_df["Lớp"] == "with_mask").sum()) if total_det else 0
        n_without = int((det_df["Lớp"] == "without_mask").sum()) if total_det else 0

        m1, m2, m3 = st.columns(3)
        m1.metric("Tổng số khuôn mặt phát hiện", total_det)
        m2.metric("✅ Đeo khẩu trang (with_mask)", n_with)
        m3.metric("❌ Không đeo / sai (without_mask)", n_without)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image_rgb, caption="Ảnh gốc", use_container_width=True)
        with col2:
            st.image(annotated_rgb, caption="Ảnh kết quả dự đoán", use_container_width=True)

        # Nút tải ảnh đã vẽ box
        buf = io.BytesIO()
        Image.fromarray(annotated_rgb).save(buf, format="PNG")
        st.download_button(
            label="⬇️ Tải ảnh kết quả (.png)",
            data=buf.getvalue(),
            file_name=f"pred_{Path(up_file.name).stem}.png",
            mime="image/png",
            key=f"dl_{idx}_{up_file.name}",
        )

        with st.expander("📋 Chi tiết các đối tượng phát hiện", expanded=(total_det > 0)):
            if total_det > 0:
                st.dataframe(det_df, use_container_width=True)
            else:
                st.write("Không phát hiện khuôn mặt nào với ngưỡng confidence hiện tại.")


if __name__ == "__main__":
    main()
