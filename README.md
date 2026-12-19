# Phát hiện đeo khẩu trang trong ảnh (Mask Wearing Detection)

Dự án xây dựng pipeline hoàn chỉnh cho bài toán **Object Detection – Phát hiện tình trạng đeo khẩu trang** (2 lớp: `with_mask`, `without_mask`) sử dụng mô hình **YOLO11**, bao gồm tiền xử lý dữ liệu, tách riêng các module `train`, `evaluate`, `utils`, notebook huấn luyện trên Kaggle và ứng dụng Web Prototype bằng Streamlit.

## 1. Cấu trúc thư mục

```text
lab05_24520772/
├── MaskFaceDataset/                 # Dataset gốc (853 ảnh PNG + 853 nhãn Pascal VOC XML)
├── configs/
│   └── config.yaml                  # Cấu hình tập trung (dữ liệu, mô hình YOLO11, train, test)
├── src/
│   ├── __init__.py
│   ├── config.py                    # Nạp & ghi đè cấu hình YAML
│   ├── data_preprocessing.py        # Chuyển VOC XML -> YOLO, chia train/val/test, thống kê EDA
│   ├── model.py                     # Khởi tạo mô hình YOLO11 & bảng tham khảo MODEL_ZOO
│   ├── train.py                     # Module & CLI huấn luyện (kèm val sau mỗi epoch để chọn best.pt)
│   ├── evaluate.py                  # Module & CLI đánh giá độc lập trên tập Test
│   └── utils/                       # Các hàm tiện ích dùng chung
│       ├── __init__.py
│       ├── paths.py                 # data_yaml_path
│       ├── visualization.py         # draw_detections, predict_samples
│       ├── inference.py             # run_inference_on_image (dùng cho Streamlit demo)
│       └── packaging.py             # package_results (.zip kết quả)
├── app_demo/
│   └── streamlit_app.py             # Web demo nhỏ gọn bằng Streamlit (Mục 5 - Option nâng cao)
├── notebooks/
│   └── mask_detection_kaggle.ipynb  # Notebook chạy trên Kaggle GPU và lưu/đóng gói kết quả
├── checkpoints/                     # Đặt file best.pt tải từ Kaggle vào đây
├── requirements.txt
└── README.md
```

## 2. Tiền xử lý dữ liệu & nhãn (Gộp 3 lớp gốc → 2 lớp)

Dataset gốc `MaskFaceDataset` có **853 ảnh** và **4.072 bounding boxes** thuộc 3 nhãn trong file XML:
- `with_mask`: 3.232 boxes
- `without_mask`: 717 boxes
- `mask_weared_incorrect`: 123 boxes

Do đề bài yêu cầu phân loại **2 lớp** (`with_mask` – đeo khẩu trang đúng, `without_mask` – không đeo khẩu trang), cấu hình mặc định trong `configs/config.yaml` gộp `mask_weared_incorrect` → `without_mask` (tổng `with_mask`: 3.232, `without_mask`: 840).

Bước chia dữ liệu **70% train / 15% val / 15% test** (597 / 128 / 128 ảnh, phân tầng theo `without_mask` với `seed=42`) và chuyển đổi nhãn Pascal VOC XML → YOLO được **tự động thực hiện trong Notebook Kaggle** vào `/kaggle/working/data/yolo` nên không cần tạo sẵn thư mục `data/` ở máy trước khi upload.

## 3. Các phiên bản YOLO11 sử dụng

| Mô hình | Mô tả | Phù hợp khi |
| :--- | :--- | :--- |
| **`yolo11s.pt` — Khuyến nghị mặc định** | YOLO11 Small (C3k2 + C2PSA attention) | Cân bằng tốt nhất giữa tốc độ và độ chính xác (mAP) cho khuôn mặt nhỏ/xa trên Kaggle T4/P100. |
| **`yolo11n.pt`** | YOLO11 Nano (~2.6M params) | Huấn luyện rất nhanh, nhẹ, phù hợp chạy demo trên CPU. |
| **`yolo11m.pt`** | YOLO11 Medium | Ưu tiên độ chính xác tối đa trên ảnh đông người. |

## 4. Hướng dẫn chạy trên Kaggle

1. **Nén toàn bộ thư mục dự án** (`lab05_24520772/`) thành 1 file `.zip` và upload lên Kaggle thành **1 Kaggle Dataset** (Kaggle sẽ tự động giải nén).
2. **Import & cấu hình Notebook**:
   - Tạo Notebook mới và import `notebooks/mask_detection_kaggle.ipynb`.
   - Bấm **Add Input** và chọn Dataset vừa upload ở bước 1.
   - Trong **Session options**: bật **GPU (T4 x2 hoặc P100)** và bật **Internet**.
3. **Chạy và lưu kết quả**:
   - Chạy bằng **Save Version → Save & Run All (Commit)** để Kaggle tự động tiền xử lý dữ liệu, huấn luyện YOLO11 (chọn `best.pt` trên `val`), đánh giá độc lập trên `test`, vẽ biểu đồ và đóng gói kết quả.
4. **Tải kết quả về máy**:
   - Vào tab **Output**, tải `mask_detection_results.zip` (chứa biểu đồ, metrics JSON, ảnh dự đoán cho báo cáo) và `best.pt`.

## 5. Chạy Web Prototype bằng Streamlit (Mục 5 - Option nâng cao)

1. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
2. Đặt file `best.pt` tải từ Kaggle vào `checkpoints/best.pt` (hoặc upload trực tiếp trên thanh sidebar của web).
3. Khởi chạy demo:
   ```bash
   streamlit run app_demo/streamlit_app.py
   ```

## 6. Chạy CLI cục bộ (nếu máy có PyTorch/GPU)

```bash
# 1. Tiền xử lý & thống kê dữ liệu
python -m src.data_preprocessing --config configs/config.yaml --plot

# 2. Huấn luyện (tự động chạy kèm val sau mỗi epoch để lưu best.pt)
python -m src.train --config configs/config.yaml --epochs 100 --weights yolo11s.pt

# 3. Đánh giá độc lập trên tập Test
python -m src.evaluate --config configs/config.yaml --weights runs/mask_yolo11s/weights/best.pt
```

## 7. Dataset gốc, dataset sau processing & Kết quả huấn luyện (Google Drive)

Nếu muốn xem kết quả huấn luyện/đánh giá, tải dataset gốc (`MaskFaceDataset`) hoặc dữ liệu đã qua xử lý, bạn có thể truy cập đường dẫn Google Drive dưới đây:

- **Google Drive (Dataset gốc, dữ liệu sau xử lý & Kết quả):** [https://drive.google.com/drive/folders/19-BouZBjf23AiRNHSrQVZ4VFPnrhGet9?usp=drive_link](https://drive.google.com/drive/folders/19-BouZBjf23AiRNHSrQVZ4VFPnrhGet9?usp=drive_link)
