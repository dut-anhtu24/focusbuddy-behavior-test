# MODULE 3: CHANGE POINT DETECTION (FOCUSBUDDY)

Module 3 chịu trách nhiệm theo dõi liên tục luồng sai số chuẩn hóa ($Z$-score) chuyển giao từ Module 2 và phát hiện các **điểm gãy thay đổi trạng thái ngồi làm việc** (**Change Point Events**) trong thời gian thực. Module này tách bạch giữa các vi chuyển động ngắn hợp lệ (1–3s) và các biến đổi tư thế công thái học tiêu cực (cúi gập người, vẹo cổ, ngửa lưng, bồn chồn) để gửi cảnh báo sang Module 4 & 5.

---

## 1. NGUỒN LUỒNG DỮ LIỆU ĐẦU VÀO (CONTRACT 3.2 TỪ MODULE 2)

* **Dataset thực nghiệm:** **MultiPosture Dataset** (Zenodo DOI: `10.5281/zenodo.14230872`) kết hợp kiểm tra NTU RGB+D Sitting Actions.
* **Quy mô tập kiểm thử:** **4,026 cửa sổ** trượt qua 6 phiên kiểm thử độc lập (`test_s0_sub12`, `test_s0_sub13`, `test_s1_sub12`, `test_s1_sub13`, `test_s2_sub12`, `test_s2_sub13`), tần số lấy mẫu luồng $5.0$ Hz ($dt = 0.20$s).
* **Mốc sự kiện Ground Truth:** **24 mốc sự kiện đổi trạng thái** thực tế (mỗi sự kiện kéo dài 13.4s đến 18.4s, gồm cúi gục `TLF`, nghiêng lệch trục `TLR`/`TLL`, ngửa lưng `TLB`).
* **Thời lượng quan sát:** Tổng cộng $804.0$ giây, trong đó thời lượng ngồi bình thường chuẩn là $412.8$ giây ($0.115$ giờ).
* **Thách thức vi chuyển động ngắn:** Có **17.2%** số bước trong các pha bình thường xuất hiện các gai sai số tạm thời ($Z > 1.0$) do cử động tay hoặc nhấp nháy tracking.

---

## 2. CHẨN ĐOÁN & SỬA LỖI TOÁN HỌC BOCPD TRONG KHÔNG GIAN LOG-SPACE

* **Nguyên nhân lỗi cũ (Score = 0):** Trong cài đặt không gian tuyến tính, khi gặp các điểm bất thường có sai số chuẩn hóa lớn ($Z = 20 \to 50$), hàm Student-$t$ `stats.t.pdf` bị underflow về 0 và bị kẹp sàn tại `1e-12`. Khi nhân với hazard $H$, likelihood bị triệt tiêu ở cả tử số và mẫu số, dẫn đến xác suất đổi đoạn chạy $P(r_t=0) \equiv 1/\lambda = 0.0125$ không đổi và luôn nhỏ hơn ngưỡng kích hoạt $0.35$.
* **Khắc phục trong Log-Space:** Sử dụng `scipy.special.logsumexp` và phân phối tiên nghiệm chuẩn mực của Adams & MacKay (2007). Khi có bất thường, $\log P(r_t=0)$ nhảy vọt và cho xác suất tiệm cận $1.0$.
* **Kết quả sau sửa đổi:** Đạt **F1 = 0.684**, **Precision = 0.929** (chỉ duy nhất 1 báo động giả), **Độ trễ phát hiện nhanh nhất: 1.81 giây**.

---

## 3. KẾT QUẢ THỰC NGHIỆM ĐO ĐƯỢC TRÊN TẬP TEST THỰC TẾ

### Bảng 1: So sánh 5 Thuật toán Baseline Cơ sở

| Thuật toán | Precision | Recall | Event F1 | Mean Delay | FAR / hour | Latency (ms/step) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CUSUM** | 0.667 | **1.000** | **0.800** | 8.49 s | 104.62 / hr | **0.0012 ms** |
| **EWMA** | 0.545 | **1.000** | 0.706 | 8.60 s | 174.37 / hr | 0.0018 ms |
| **BOCPD (Log-Space Fixed)** | **0.929** | 0.542 | 0.684 | **1.81 s** | **8.72 / hr** | 1.0444 ms |
| **Isolation Forest** | **1.000** | 0.667 | **0.800** | 7.89 s | **0.00 / hr** | 10.4462 ms |
| **One-Class SVM** | 0.467 | 0.875 | 0.609 | 7.46 s | 209.24 / hr | 0.5743 ms |

---

## 4. HIỆU QUẢ CỦA CÁC GIẢI PHÁP CẢI TIẾN TRONG PIPELINE

Các cải tiến trong `src/improvements.py` gồm:
1. **PersistenceFilter:** Khử rung vi chuyển động (yêu cầu duy trì $\ge K=2$ bước liên tục).
2. **AdaptiveThresholdManager:** Thích nghi ngưỡng động theo phương sai nền cá nhân.
3. **ContributionAwareGate:** Xác nhận sự tham gia của các đặc trưng tư thế đầu/thân mình (`pitch_drop`, `yaw_ratio`, `nose_y`).

### Bảng 2: So sánh Baseline vs Cải tiến

| Thuật toán | Precision | Recall | Event F1 | Mean Delay | FAR / hour | Chi phí Latency |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CUSUM (Gốc)** | 0.667 | **1.000** | **0.800** | 8.49 s | 104.62 / hr | **0.0012 ms** |
| **Adaptive CUSUM (Cải tiến)** | **0.750** | 0.750 | 0.750 | 11.90 s | **52.31 / hr** | 0.0106 ms |
| **EWMA (Gốc)** | 0.545 | **1.000** | 0.706 | 8.60 s | 174.37 / hr | 0.0018 ms |
| **Adaptive EWMA (Cải tiến)** | 0.600 | 0.750 | 0.667 | 11.90 s | 104.62 / hr | 0.0021 ms |
| **BOCPD (Log-Space)** | 0.929 | 0.542 | 0.684 | **1.81 s** | **8.72 / hr** | 1.0444 ms |
| **Isolation Forest** | **1.000** | 0.667 | **0.800** | 7.89 s | **0.00 / hr** | 10.4462 ms |

> **Điểm nổi bật:** **Adaptive CUSUM** cắt giảm **50% báo động giả** so với CUSUM gốc (từ 104.62 xuống 52.31 / giờ), tăng Precision lên 0.750 với chi phí tính toán chỉ **0.0106 ms/step**, rất lý tưởng cho Raspberry Pi 4.

---

## 5. HƯỚNG DẪN TÁI HIỆN THỰC NGHIỆM

```bash
# 1. Chuẩn bị luồng dữ liệu và trích xuất mốc sự kiện ground truth
cd module3_changepoint/data
python prepare_stream.py

# 2. Chạy toàn bộ quá trình thực nghiệm và xuất biểu đồ
cd ../..
python module3_changepoint/build_and_run_module3_nb.py
```

* Toàn bộ 4 biểu đồ trực quan (`fig1` đến `fig4`) và bảng metrics (`module3_metrics.csv`, `module3_root_cause_attribution.csv`) được lưu tại `module3_changepoint/outputs/`.
* Notebook hoàn chỉnh lưu đầy đủ output tại `module3_changepoint/notebooks/exp_module3_changepoint.ipynb`.
