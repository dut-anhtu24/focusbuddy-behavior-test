# MODULE 2: PERSONAL BASELINE LEARNING (FOCUSBUDDY)

Module 2 chịu trách nhiệm học không giám sát phân phối nhịp điệu ngồi làm việc bình thường của từng cá nhân (**Personal Normal Rhythm**) từ luồng vector đặc trưng 16 chiều trích xuất từ Module 1 ở tần số **10 Hz**. Module này tính toán sai số tái tạo/dự đoán có tính đến mặt nạ che khuất (**Masked Error**), chuẩn hóa thành **Z-score** theo phiên/cá nhân, và chuyển giao sang Module 3.

---

## 1. NGUỒN DỮ LIỆU THỰC TẾ & CHIA TẬP CHỐNG RÒ RỈ (ZERO DATA LEAKAGE)

* **Dataset thực nghiệm:** **MultiPosture Dataset** (Zenodo DOI: `10.5281/zenodo.14230872`), thu thập từ 13 đối tượng (P1 đến P13) với MediaPipe Pose Heavy 3D Landmarks và nhãn tư thế ngồi thực tế (`TUP`: Thẳng lưng chuẩn; `TLF`: Cúi gập người phía trước; `TLR`/`TLL`: Lệch trục sang phải/trái; `TLB`: Ngả lưng ra sau).
* **Kiểm tra NTU RGB+D:** Đi kèm script `data/prepare_ntu_rgbd.py` để kiểm tra và xử lý các hành động ngồi tương tác bàn học (A028, A030, A081, A082, A083, A102) khi người dùng cung cấp đường dẫn local.
* **Quy mô tập dữ liệu:** Tổng cộng **14,208 cửa sổ trượt** ($T=60$ timesteps @ 10 Hz = 6.0 giây, $stride=10$ timesteps = 1.0 giây).
* **Phân tách nghiêm ngặt theo đối tượng (Subject-wise Split):**
  - **Tập Train (Sub 1..9):** 8,658 cửa sổ (100% tư thế chuẩn `TUP`, nhãn $y=0$).
  - **Tập Val (Sub 10..11):** 1,524 cửa sổ (100% tư thế chuẩn `TUP`, dùng cho early stopping và xác định ngưỡng nền).
  - **Tập Test (Sub 12..13):** 4,026 cửa sổ (48.73% tỷ lệ bất thường, gồm 2,064 cửa sổ bình thường và 1,962 cửa sổ biến đổi tư thế/nghiêng vẹo/cúi gục).
  - **Tỷ lệ keypoint hợp lệ (Mask ratio):** 95.8% (bảo toàn thông tin che khuất thay vì xóa ngầm).

---

## 2. CẤU TRÚC ĐẦU VÀO & ĐẦU RA (CONTRACTS)

### Contract 3.1: Dữ liệu đầu vào (`BaselineInputBatch`)
* **Tensor đầu vào `X`:** Shape `(B, 60, 16)` tương ứng 6.0 giây lịch sử trượt với bước nhảy 1.0 giây.
* **Mặt nạ chất lượng `mask`:** Shape `(B, 60, 1)` hoặc `(B, 60, 16)` với giá trị `0.0` (khi `presence_ratio < 0.5` hoặc `confidence_score < 0.4`) và `1.0` cho các khung hình hợp lệ.
* **16 Đặc trưng:**
  - `0..1`: `nose_x`, `nose_y`
  - `2..5`: `left_wrist_x`, `left_wrist_y`, `right_wrist_x`, `right_wrist_y`
  - `6..9`: `left_elbow_x`, `left_elbow_y`, `right_elbow_x`, `right_elbow_y`
  - `10`: `kinetic_energy` ($E_k$)
  - `11`: `yaw_ratio` (ngoảnh mặt lệch trục)
  - `12`: `pitch_drop` (tư thế cúi gục đầu)
  - `13`: `posture_stability_sec` (bộ đếm tích lũy độ ổn định tư thế)
  - `14`: `presence_ratio` (tỷ lệ hiện diện người)
  - `15`: `confidence_score` (độ tin cậy keypoint)

### Contract 3.2: Dữ liệu đầu ra chuyển giao Module 3 (`BaselineErrorOutput`)
* `timestamp_sec`: Thời điểm kết thúc cửa sổ (giây).
* `raw_error`: Sai số MSE tái tạo/dự đoán có áp dụng trọng số mặt nạ.
* `normalized_error`: Z-score chuẩn hóa theo giá trị trung bình/trung vị và độ lệch chuẩn/MAD của tập Validation nền:
  $$e_t^{norm} = \frac{e_t^{raw} - \mu_{val}}{\sigma_{val}} \quad \text{hoặc} \quad e_t^{robust} = \frac{e_t^{raw} - \text{median}_{val}}{1.4826 \cdot \text{MAD}_{val}}$$
* `feature_contributions`: Mảng 16 phần tử biểu thị sai số đóng góp của từng đặc trưng.
* `quality_flag`: `True` nếu khung hình đủ điều kiện chất lượng camera.

---

## 3. KẾT QUẢ THỰC NGHIỆM ĐO ĐƯỢC TRÊN DỮ LIỆU THỰC TẾ (NVIDIA RTX 5050 GPU)

### Bảng 1: So sánh 5 mô hình Baseline chuẩn (16 chiều trên 4,026 Test Windows)

| Mô hình | AUROC | AUPRC | Best F1-score | Ngưỡng tối ưu ($Z^*$) | Latency (ms/window) | Số tham số | Đánh giá kiến trúc |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **StatisticalBaseline** | 0.6068 | 0.6819 | 0.6751 | -1.295 | **0.048 ms** | **32** | Cực nhanh nhưng không nắm bắt được động học chuỗi |
| **LSTMAutoencoder** | 0.6679 | **0.7572** | 0.7071 | -0.917 | **1.371 ms** | 16,448 | AUPRC cao nhất, cân bằng hoàn hảo giữa độ nhạy và độ trễ Edge |
| **TransformerAutoencoder** | **0.7442** | 0.7426 | **0.8162** | +3.312 | 2.153 ms | 18,160 | **AUROC & F1 cao nhất toàn diện**, phân biệt sắc nét biến đổi tư thế |
| **CausalTCNPredictor** | 0.6069 | 0.6939 | 0.6553 | -2.246 | 2.700 ms | 16,176 | Dự đoán 1-step nhân quả nhạy với dao động tự nhiên của bàn tay |
| **VariationalAutoencoder (Seq-VAE)** | 0.6088 | 0.7209 | 0.6689 | -1.260 | 1.671 ms | 13,264 | Ràng buộc phân phối chuẩn vô tình dung nạp các tư thế lệch nhẹ |

---

## 4. KIỂM CHỨNG THỰC NGHIỆM GIẢ THUYẾT: ABLATION STUDY (16D vs 15D)

### Bảng 2: Đối chứng hiệu năng khi loại bỏ biến tích lũy `posture_stability_sec`

| Mô hình | Số chiều đặc trưng | AUROC | AUPRC | Best F1 | Độ trễ (ms) | Phân tích tác động |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **LSTMAutoencoder (16D)** | 16 | **0.6679** | **0.7572** | **0.7071** | 1.37 ms | Biến tích lũy giúp LSTM củng cố sự phân biệt trạng thái tĩnh |
| **LSTMAutoencoder (15D)** | 15 | 0.6538 | 0.7336 | 0.6553 | 1.66 ms | Hiệu năng sụt giảm khi mất thông tin tích lũy thời gian |
| **TransformerAutoencoder (16D)** | 16 | 0.7442 | **0.7426** | **0.8162** | 2.15 ms | Self-Attention tự nhiên phân rã và xử lý trơn tru biến bậc thang |
| **TransformerAutoencoder (15D)** | 15 | **0.7458** | 0.7417 | 0.8129 | 2.11 ms | Hiệu năng hoàn toàn ổn định (AUROC 0.7458 vs 0.7442) |

> **Khuyến nghị:** Transformer miễn nhiễm với sự gián đoạn của biến bậc thang. Đối với mô hình tuần tự như LSTM, nên áp dụng hàm bão hòa phi tuyến `tanh(t / 30.0)` hoặc nén logarithm `log(1 + t)` (như trong `StabilityVariableController`) thay vì loại bỏ hoàn toàn.

---

## 5. SO SÁNH CÁC GIẢI PHÁP CẢI TIẾN TRONG PIPELINE

Các giải pháp trong `src/improvements.py` được đối chứng thực nghiệm:
1. **ContextAwareAutoencoder:** Mô hình hóa $K=3$ prototype bối cảnh làm việc hợp lệ.
2. **RobustScoreCalibrator:** Chuẩn hóa sai số dựa trên Median Absolute Deviation (MAD).
3. **QualityAwareLoss:** Masking có trọng số độ tin cậy để triệt tiêu nhiễu che khuất.

### Bảng 3: So sánh Baseline vs Cải tiến

| Mô hình / Cải tiến | AUROC | AUPRC | Best F1 | Latency | Tham số | Nhận xét thực nghiệm |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **TransformerAutoencoder** | **0.7442** | 0.7426 | **0.8162** | 2.15 ms | 18,160 | Lựa chọn số 1 cho Workstation / Desktop AI |
| **LSTMAutoencoder** | 0.6679 | **0.7572** | 0.7071 | **1.37 ms** | 16,448 | Lựa chọn số 1 cho Edge AI / Embedded Robot |
| **ContextAware_AE + Std Z-Score** | 0.5613 | 0.6851 | 0.6553 | 2.36 ms | **10,144** | Prototype không giám sát vô tình hấp thụ cả tư thế nghiêng lệch |
| **ContextAware_AE + Robust MAD** | 0.5613 | 0.6851 | 0.6553 | 2.36 ms | **10,144** | MAD ($1.4826 \times 3.807 = 5.644$) triệt tiêu phương sai nhiễu biên |

---

## 6. HƯỚNG DẪN TÁI HIỆN THỰC NGHIỆM

```bash
# 1. Tải và chuẩn bị bộ dữ liệu MultiPosture từ Zenodo
cd module2_baseline/data
python prepare_data.py

# 2. Chạy toàn bộ quá trình huấn luyện và đánh giá trên GPU
cd ../..
python module2_baseline/build_and_run_module2_nb.py
```

* Tất cả các checkpoint mô hình (`.pt`), biểu đồ chất lượng cao (`fig1` đến `fig4`) và bảng metrics (`.csv`, `.json`) được lưu tại `module2_baseline/outputs/`.
* Luồng sai số tối ưu chuẩn Contract 3.2 được xuất tự động sang `module3_changepoint/data/module2_best_error_stream.csv` và `.npz`.
