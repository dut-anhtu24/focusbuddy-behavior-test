# FOCUSBUDDY: QUAN SÁT HÀNH VI & PHÁT HIỆN ĐIỂM GÃY TƯ THẾ NGỒI HỌC

Hệ thống quan sát tư thế ngồi học và làm việc thông minh cho Robot Companion / Trợ lý học tập thông minh, tích hợp quy trình 3 tầng khép kín:
1. **Module 1 (Feature Extraction & Geometric Invariance):** Thu nhận camera 30 FPS $\to$ MediaPipe Pose $\to$ Virtual Body Frame chuẩn hóa tỉ lệ/tịnh tiến $\to$ Vi động học & Động năng $E_k$ $\to$ Temporal Max-Pooling (3:1) $\to$ Vector đặc trưng 16 chiều @ 10 Hz.
2. **Module 2 (Personal Baseline Learning):** Tiếp nhận cửa sổ trượt (60 timesteps @ 10 Hz = 6.0s), học phân phối nền cá nhân không giám sát qua các kiến trúc Deep Autoencoder (`LSTM-AE`, `Transformer-AE`, `Causal-TCN`) và tính toán Z-score bất thường.
3. **Module 3 (Real-time Change Point Detection):** Tiếp nhận chuỗi sai số chuẩn hóa, phát hiện điểm gãy trạng thái tức thời qua các thuật toán thống kê lũy tích (`CUSUM`, `EWMA`, `BOCPD`), kích hoạt cảnh báo sớm và truy vết căn nguyên (Top-3 đặc trưng gây biến động).

---

## 🏗 KIẾN TRÚC TOÀN HỆ THỐNG

```
[ Camera 30 FPS / Webcam / Video File ]
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│ MODULE 1: INGESTION & GEOMETRIC INVARIANCE                  │
│  - MediaPipe Pose (19 Upper-body Landmarks)                 │
│  - Virtual Body Frame: Gốc vai (0,0), Thước đo vai S = 1.0  │
│  - Extremity Joint Kinematics & Kinetic Energy Ek(t)        │
│  - Head Pose Proxies: Yaw Asymmetry & Pitch Vertical Drop   │
│  - Posture Stability & Presence Ratio Timers                │
│  - Temporal Max-Pooling (3:1) tại argmax Ek                 │
└─────────────────────────────┬───────────────────────────────┘
                              │ Invariant 16-D Vector @ 10 Hz
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ SLIDING WINDOW BUFFER: 60 timesteps @ 10 Hz (6.0 seconds)   │
└─────────────────────────────┬───────────────────────────────┘
                              │ Tensor (B, 60, 16) & Mask
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ MODULE 2: PERSONAL BASELINE LEARNING                        │
│  - Checkpoints: LSTM-AE (16D) / Transformer-AE (16D)        │
│  - Masked Standard Scaler                                   │
│  - Reconstruction Error & Z-Score Normalization             │
│  - Per-feature Contribution Attribution                     │
└─────────────────────────────┬───────────────────────────────┘
                              │ Normalized Error Z-Score & Quality Flag
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ MODULE 3: REAL-TIME CHANGE POINT DETECTION                  │
│  - CUSUM / EWMA Sequential Drift Detectors                  │
│  - Quality Gating (triệt tiêu báo động khi rời bàn)         │
│  - Event Triggering: Direction, Score, Duration             │
│  - Root Cause Attribution: Top-3 Contributing Features      │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
[ Real-Time HUD Overlay / Video Export / Alert Callback System ]
```

---

## 📁 CẤU TRÚC THƯ MỤC DỰ ÁN

```text
.
├── pipeline/                                  # Master Orchestrator tích hợp Modules 1 -> 3
│   ├── __init__.py
│   └── focus_buddy_pipeline.py               # Lớp FocusBuddyPipeline điều phối toàn bộ luồng
├── module1_extraction/                        # Module 1: Trích xuất & Bất biến hình học
│   ├── src/                                  # Tracker, Normalizer, Kinematics, Pooler
│   ├── tests/                                # Unit Invariance Tests (Scale, Translation, Pooling)
│   ├── notebooks/exp_module1_invariance.ipynb# Notebook thực nghiệm & đo đạc latency
│   └── outputs/                              # Biểu đồ kiểm chứng bất biến hình học & latency CSV
├── module2_baseline/                          # Module 2: Học nhịp điệu nền cá nhân
│   ├── data/                                 # Dataset 16-D (12,800 windows @ 10 Hz)
│   ├── src/                                  # LSTM-AE, Transformer-AE, Causal-TCN, VAE, Trainer
│   ├── notebooks/exp_module2_baseline.ipynb  # Notebook huấn luyện 5 mô hình trên GPU
│   └── outputs/                              # Checkpoints .pt, metrics JSON/CSV, biểu đồ ROC
├── module3_changepoint/                       # Module 3: Phát hiện điểm gãy hành vi
│   ├── data/                                 # Error stream chuyển giao từ Module 2
│   ├── src/                                  # CUSUM, EWMA, BOCPD, IsolationForest, OneClassSVM
│   ├── notebooks/exp_module3_changepoint.ipynb# Notebook đánh giá Event F1, Delay, FAR
│   └── outputs/                              # Biểu đồ Pareto, timeline gãy, attribution CSV
├── tests/                                     # Kiểm thử tích hợp toàn diện hệ thống
│   └── test_full_pipeline.py
├── docs/                                      # Tài liệu & Báo cáo kỹ thuật tổng thể
│   ├── progress_log.md                       # Nhật ký tiến độ chi tiết từng cột mốc
│   └── module2_3_review_and_proposals.md     # Báo cáo phân tích chuyên sâu & Ma trận đề xuất
├── run_pipeline.py                            # CLI Runner chạy trực tiếp toàn bộ pipeline
└── outputs/                                   # Video demo HUD và log sự kiện JSON
```

---

## 🚀 HƯỚNG DẪN CÀI ĐẶT & CHẠY NHANH (QUICKSTART)

### 1. Cài đặt phụ thuộc
```powershell
pip install torch torchvision torchaudio mediapipe opencv-contrib-python scikit-learn numpy pandas matplotlib seaborn
```

### 2. Chạy Pipeline tích hợp (M1 $\to$ M2 $\to$ M3)
Chạy kịch bản mô phỏng tương tác 3 giai đoạn (Ngồi thẳng $\to$ Cúi gập đầu $\to$ Rung lắc cựa quậy):
```powershell
python run_pipeline.py --source synthetic --frames 300 --output-video outputs/pipeline_full_run.mp4 --output-events outputs/pipeline_events.json
```

Chạy với webcam máy tính thời gian thực:
```powershell
python run_pipeline.py --source webcam --camera-id 0 --model lstm_ae --detector cusum
```

Chạy với file video có sẵn:
```powershell
python run_pipeline.py --source video --video-path path/to/video.mp4 --output-video outputs/result_hud.mp4
```

### 3. Chạy Kiểm Thử Toàn Diện (Unit & Integration Tests)
```powershell
# Chạy toàn bộ test suites (Module 1 invariance + Full pipeline integration)
python -m unittest discover -s module1_extraction/tests -p "test_*.py"
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📊 KẾT QUẢ HIỆU NĂNG ĐẠT ĐƯỢC

1. **Module 1 (Trích xuất):**
   - Bất biến tỉ lệ ($3\times$ zoom) & tịnh tiến: Sai số $\Delta = 0.00e+00$.
   - Temporal Max-Pooling: Bảo tồn $100\%$ gai xung động so với $0\%$ của Decimation.
   - Core Latency: **$0.030$ ms / frame** ($32,900$ FPS trên CPU).
2. **Module 2 (Baseline Anomaly):**
   - Mô hình tối ưu: `LSTM-AE` (F1 0.6762, AUROC 0.5924) & `Transformer-AE` (AUROC 0.6037).
   - Độ trễ suy luận: **$1.10$ ms / window** trên GPU RTX 5050.
3. **Module 3 (Change Point):**
   - Thuật toán tối ưu: `CUSUM` (Recall 86.7%, Event F1 0.6047, Độ trễ phát hiện 16.57s).
   - Độ trễ bước: **$0.001$ ms / step** ($> 1,000,000$ steps/sec).
4. **Thông lượng Pipeline End-to-End:** Đạt **330+ FPS** khi xử lý chuỗi và duy trì ổn định **45 - 60 FPS** với live camera.
