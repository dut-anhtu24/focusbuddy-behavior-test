# DỮ LIỆU CỦA MODULE 1 (MODULE 1 DATASET & VIDEO STREAMS)

---

## 1. BẢN CHẤT DỮ LIỆU CỦA MODULE 1
Trong hệ sinh thái **FocusBuddy**, Module 1 là **Tầng thu nhận & Trích xuất đặc trưng (Video Ingestion Layer)**:
- **Đầu vào của Module 1:** KHÔNG PHẢI là bảng số liệu hay vector, mà là **chuỗi khung hình video camera thô (RGB/BGR @ 30 FPS)** từ webcam hoặc file video `.mp4`.
- **Đầu ra của Module 1:** Vector đặc trưng **16 chiều bất biến hình học @ 10 Hz** (sau khi nén Temporal Max-Pooling 3:1).
- **Mối quan hệ với Module 2:** Tập dữ liệu `module2_baseline/data/behavior_dataset_16d.npz` (12,800 cửa sổ trượt) chính là **sản phẩm đầu ra được trích xuất từ các video này** để đưa vào huấn luyện mạng Deep Autoencoder.

---

## 2. CẤU TRÚC THƯ MỤC DỮ LIỆU `module1_extraction/data/`

```text
module1_extraction/data/
├── README.md                                  # Tài liệu thuyết minh dữ liệu
├── prepare_video_data.py                      # Script sinh và trích xuất dữ liệu video tự động
├── extracted_10hz_sample.csv                  # Dữ liệu 16-D đã trích xuất (định dạng CSV)
├── extracted_10hz_sample.npz                  # Dữ liệu 16-D đã trích xuất (định dạng NumPy)
└── sample_videos/                             # Thư mục chứa 6 video benchmark mẫu (.mp4)
    ├── sample_normal_sitting.mp4              # 1. Ngồi thẳng, học tập trung (120 frames @ 30 FPS)
    ├── sample_slouching_slump.mp4             # 2. Cúi gập đầu sát bàn, mệt mỏi (120 frames @ 30 FPS)
    ├── sample_fidgeting_restless.mp4          # 3. Rung lắc tay chân, cựa quậy (120 frames @ 30 FPS)
    ├── sample_turning_away.mp4                # 4. Ngoảnh đầu sang hai bên, xao nhãng (120 frames @ 30 FPS)
    ├── sample_leave_desk.mp4                  # 5. Rời khỏi bàn, ghế trống (90 frames @ 30 FPS)
    └── sample_full_transition_session.mp4     # 6. Phiên làm việc liên tục 10s (300 frames) đầy đủ các pha
```

---

## 3. CHI TIẾT CÁC VIDEO BENCHMARK MẪU

| Tên Video | Thời lượng | Kịch bản hành vi | Đặc trưng nổi bật |
| :--- | :---: | :--- | :--- |
| `sample_normal_sitting.mp4` | 4.0s (120f) | Ngồi học tập trung, nhịp điệu nền bình thường. | $E_k \le 0.05$, $|yaw| \le 0.35$, $pitch \approx -0.42$. |
| `sample_slouching_slump.mp4` | 4.0s (120f) | Mệt mỏi, cúi đầu dần xuống mặt bàn. | $pitch\_drop$ tăng dần từ $-0.42 \to -0.05$. |
| `sample_fidgeting_restless.mp4` | 4.0s (120f) | Bồn chồn, rung lắc cánh tay và cựa quậy. | $E_k > 0.15$ (xuất hiện các gai nhọn xung động). |
| `sample_turning_away.mp4` | 4.0s (120f) | Ngoảnh mặt sang trái/phải xem điện thoại. | $|yaw\_ratio| > 0.35$. |
| `sample_leave_desk.mp4` | 3.0s (90f) | Người học đứng dậy rời khỏi ghế. | $presence\_ratio < 0.5$ (kích hoạt Quality Gate `ABSENT`). |
| `sample_full_transition_session.mp4`| 10.0s (300f)| Phiên học liên tục: Tập trung $\to$ Cúi gục $\to$ Cựa quậy $\to$ Rời bàn. | Kiểm thử toàn diện sự dịch chuyển trạng thái. |

---

## 4. HƯỚNG DẪN TẠI LẠI HOẶC TRÍCH XUẤT THÊM VIDEO

### Chạy lại script chuẩn bị dữ liệu:
```powershell
python module1_extraction/data/prepare_video_data.py
```

### Chạy trích xuất Module 1 trên một video bất kỳ của người dùng:
```python
from module1_extraction.src.extractor import FeatureExtractor

extractor = FeatureExtractor()
samples = extractor.process_video("path/to/your_webcam_recording.mp4")

print(f"Đã trích xuất {len(samples)} vector 16-D @ 10 Hz.")
# Mỗi sample chứa vector_16d (shape 16,), timestamp_sec, và is_valid flag.
```
