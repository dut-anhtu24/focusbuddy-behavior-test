# NHẬT KÝ TIẾN ĐỘ THỰC NGHIỆM (PROGRESS LOG)
**Dự án:** FocusBuddy - Hành vi & Điểm gãy tư thế làm việc  
**Môi trường:** Python 3.13 / PyTorch CUDA (NVIDIA RTX 5050 Laptop GPU 8GB VRAM)  
**Tọa độ workspace:** `D:\DUT AI CLUB\PROJECT\FORCUS_BUDDY\THUC NGHIEM\behavior-keypoint`

---

## 📌 BẢNG THEO DÕI CỘT MỐC

| Cột mốc | Mô tả | Trạng thái | Ghi chú & Artifacts |
|---|---|:---:|---|
| **Cột mốc 1** | Khởi tạo cấu trúc dự án & Chuẩn bị Dataset 16-D chuẩn Contract | ✅ HOÀN THÀNH | 12,800 windows (Train: 8,715, Val: 1,295, Test: 2,790) |
| **Cột mốc 2** | Triển khai mã nguồn Module 2 (`src/*.py`) & Thực thi Train/Eval Notebook | ✅ HOÀN THÀNH | Đã train 5 models, lưu 3 fig PNG, xuất stream sang Module 3 |
| **Cột mốc 3** | Chuyển giao Error Stream sang Module 3 & Thực thi Change Point Notebook | ✅ HOÀN THÀNH | Đã chạy 5 detectors, lưu 3 fig PNG, xuất metrics & attribution |
| **Cột mốc 4** | Hoàn thiện tài liệu kỹ thuật & Báo cáo đề xuất tích hợp Pipeline tổng | ✅ HOÀN THÀNH | `module2_3_review_and_proposals.md` hoàn thành toàn diện |
| **Cột mốc 5** | Triển khai & Kiểm chứng Module 1 (Trích xuất 16-D & Bất biến hình học) | ✅ HOÀN THÀNH | Đầy đủ 6 modules `.py`, 4 unit tests (100% pass), notebook, demo pipeline |
| **Cột mốc 6** | Tải Dataset thực tế MultiPosture Zenodo, Đánh giá lại Module 2 & Phát triển Cải tiến Pipeline | ✅ HOÀN THÀNH | 14,208 windows, 5 baseline + ablation 15D + context-aware, 4 figs PNG, report `module2_evaluation_and_best_solution.md` |
| **Cột mốc 7** | Tái kiểm thử Module 3 trên Dataset thực tế, Sửa lỗi BOCPD Log-Space & Phát triển Cải tiến Lai | ✅ HOÀN THÀNH | 4,026 windows, 24 ground-truth events, sửa triệt để BOCPD, Adaptive CUSUM/EWMA, 4 figs PNG, report `module3_evaluation_and_best_solution.md` |

---

## 📝 NHẬT KÝ CHI TIẾT THEO TỪNG BƯỚC

### [2026-11-21 15:52] Bước 1: Khởi tạo cấu trúc thư mục & Môi trường
- Đã xác thực môi trường GPU: NVIDIA RTX 5050 (8GB VRAM), CUDA active.
- Đã cài đặt bổ sung `nbconvert` và `ipykernel` phục vụ thực thi notebook tự động.
- Đã tạo cấu trúc các thư mục: `docs/`, `module2_baseline/` (data, src, notebooks, outputs), `module3_changepoint/` (data, src, notebooks, outputs).
- Đã chạy `prepare_data.py`: sinh 12,800 windows (T=60, F=16) tách theo session/subject (Train: 68.1%, Val: 10.1%, Test: 21.8%, Anomaly ratio Test: 19.32%).

### [2026-11-21 16:08] Bước 2: Hoàn thành Huấn luyện & Đánh giá Module 2
- Đã hoàn thiện 100% mã nguồn trong `module2_baseline/src/`:
  - `contracts.py`: Dataclass `BaselineInputBatch` & `BaselineErrorOutput`.
  - `dataset.py`: `SittingPoseDataset`, `MaskedStandardScaler` có floor variance threshold chống phân kỳ.
  - `models.py`: Cài đặt 5 mô hình: `StatisticalBaseline`, `LSTMAutoencoder`, `TransformerAutoencoder`, `CausalTCNPredictor`, `VariationalAutoencoder`.
  - `trainer.py`: Huấn luyện GPU với Early Stopping, Masked MSE Loss và Checkpoint lưu `.pt`.
  - `evaluator.py`: Tính Z-score chuẩn hóa theo validation baseline cá nhân, AUROC, AUPRC, F1 vector hóa, latency ms/window và parameter count.
- Đã thực thi notebook `module2_baseline/notebooks/exp_module2_baseline.ipynb` lưu output cell đầy đủ.
- Đã lưu các biểu đồ: `fig1_data_distribution.png`, `fig2_training_curves.png`, `fig3_error_distribution_and_roc.png`.
- Đã kiểm chứng giả thuyết biến `posture_stability_sec` qua ablation study 16D vs 15D.
- Đã xuất chuỗi lỗi tối ưu sang `module3_changepoint/data/module2_best_error_stream.csv` và `.npz`.
- Đã viết tài liệu kỹ thuật `module2_baseline/README.md`.

### [2026-11-21 16:11] Bước 3: Hoàn thành Đánh giá Module 3 (Change Point Detection)
- Đã hoàn thiện 100% mã nguồn trong `module3_changepoint/src/`:
  - `contracts.py`: Dataclass `ChangePointEvent` (triggered, score, direction, duration, top_contributing_features, camera_quality_ok).
  - `detectors.py`: Cài đặt 5 thuật toán: `CUSUMDetector`, `EWMADetector`, `BOCPDDetector`, `IsolationForestDetector`, `OneClassSVMDetector`.
  - `evaluator.py`: Đánh giá Event-level Precision/Recall/F1 (dung sai $\pm 3.0$s), Mean Detection Delay, False Alarm Rate (FAR/hour), Step Latency.
- Đã thực thi notebook `module3_changepoint/notebooks/exp_module3_changepoint.ipynb` lưu output cell đầy đủ.
- Đã lưu các biểu đồ:
  - `fig1_sample_timeline.png`: Chuỗi thời gian mẫu phân tích trực quan tín hiệu sai số, tích lũy thống kê CUSUM/BOCPD và mốc sự kiện ground truth.
  - `fig2_delay_vs_far.png`: Biểu đồ Pareto đánh đổi giữa Detection Delay và False Alarm Rate (FAR).
  - `fig3_event_f1_and_latency.png`: Biểu đồ cột so sánh Event F1-score và Step Latency (ms).
- Đã xuất `module3_metrics.csv`, `module3_metrics.json`, `module3_root_cause_attribution.csv`.
- Đã viết tài liệu kỹ thuật `module3_changepoint/README.md`.

### [2026-11-21 16:13] Bước 4: Hoàn thành Báo cáo Tổng kết & Đề xuất Tích hợp Pipeline
- Đã hoàn thành báo cáo chuyên sâu `docs/module2_3_review_and_proposals.md`:
  - Phân tích chi tiết ưu/nhược điểm, tính ổn định và chi phí tính toán của từng mô hình Module 2 và Module 3.
  - Ma trận đề xuất triển khai theo 4 kịch bản: Edge Device (Raspberry Pi 4 / Jetson), Workstation có GPU, Môi trường nhiều che khuất, Thích nghi nhanh.
  - Kiến trúc phân tách biến `posture_stability_sec` ra khỏi Autoencoder để giảm phương sai nhiễu nền.
  - Cơ chế Quality Gating triệt tiêu báo động giả khi người dùng rời bàn làm việc.
  - Cơ chế bắt chéo đặc trưng tại Module 4 để phân tách giữa "Tư thế suy ngẫm hợp lệ" và "Mệt mỏi / Cúi gục".

### [2026-11-21 16:44] Bước 5: Hoàn thành Triển khai & Tích hợp Module 1 (Trích xuất 16-D & Bất biến hình học)
- Đã hoàn thiện 100% mã nguồn chuẩn OOP trong `module1_extraction/src/`:
  - `contracts.py`: Dataclass `Keypoint`, `RawKeypointPacket`, `NormalizedKeypoints`, `KinematicsData`, `HeadPoseProxies`, `NormalizedFeatures` (Vector 16-D).
  - `pose_tracker.py`: Wrapper BlazePose / MediaPipe Pose trích xuất 19 Upper-body Landmarks.
  - `geometric_normalizer.py`: Khử biến thiên hình học qua Virtual Body Frame (Gốc tọa độ tại trung điểm vai $(0, 0)$, thước đo độ rộng vai Euclidean $S = 1.0$).
  - `kinematics_engine.py`: Vận tốc khớp chi ngoại vi và Động năng cựa quậy vi mô $E_k(t) = \frac{1}{4}\sum_{j \in J_{ext}} \|v_{t,j}\|^2$.
  - `head_pose_proxies.py`: Chỉ số hình học $yaw\_ratio = \frac{d_L - d_R}{d_L + d_R + \epsilon} \in [-1, 1]$ và $pitch\_drop = z_{nose}^{(y)}$.
  - `stability_presence_timer.py`: Quản lý bộ đếm thời gian ngồi tĩnh tại `posture_stability_sec` và tỷ lệ hiện diện `presence_ratio` trong 30 khung hình gần nhất.
  - `temporal_pooler.py`: Kỹ thuật Temporal Max-Pooling (3:1) theo $\arg\max E_k$ nén 30 FPS xuống 10 FPS, bảo toàn 100% các xung động tức thời.
  - `extractor.py`: Facade `FeatureExtractor` tích hợp trọn vẹn luồng trích xuất từ ảnh/video sang 16-D vector.
- Đã thiết lập và chạy thành công 4 Unit Tests (`test_scale_invariance.py`, `test_translation_invariance.py`, `test_temporal_pooling.py`, `test_feature_extractor.py`) với tỷ lệ pass **100%**:
  - Sai số bất biến tỉ lệ ($3\times$ zoom shift): $\Delta < 10^{-6}$ ($0.00e+00$).
  - Sai số bất biến tịnh tiến ($dx=+300, dy=+200$): $\Delta < 10^{-6}$ ($0.00e+00$).
  - Tỷ lệ bảo toàn gai xung động cựa quậy của Max-Pooling: $100\%$ (so với $0\%$ của Decimation).
- Đã khởi tạo và chạy hoàn tất notebook `module1_extraction/notebooks/exp_module1_invariance.ipynb`, lưu 3 hình ảnh biểu đồ tại `module1_extraction/outputs/`:
  - `exp_geometric_invariance.png`
  - `exp_head_pose_proxies.png`
  - `exp_temporal_max_pooling_comparison.png`
  - `module1_benchmark_latency.csv` (Độ trễ Core Module 1 đạt **0.030 ms**, tương đương **32,900 FPS** trên CPU).
- Đã hoàn thành runner demo end-to-end `module1_extraction/demo_pipeline.py` kết nối trực tiếp luồng **Module 1 $\to$ Module 2 $\to$ Module 3**, xuất video HUD trực quan `pipeline_demo_output.mp4`.
- Đã viết tài liệu kỹ thuật toàn diện `module1_extraction/README.md`.
- Toàn bộ 3 Modules (Module 1 Ingestion, Module 2 Baseline, Module 3 Change Point) đã liên kết thành một pipeline hoàn chỉnh, khép kín!

### [2026-11-23 20:40] Bước 6: Tải Dataset thực tế MultiPosture, Tái kiểm thử toàn diện Module 2 & Phát triển Cải tiến Pipeline
- **Dataset thực tế:**
  - Tải tự động bộ dữ liệu **MultiPosture** trên Zenodo (DOI: `10.5281/zenodo.14230872`), kích thước 9.3 MB, 13 đối tượng (P1..P13) với 3D Upper-body Landmarks từ MediaPipe Pose Heavy.
  - Viết sẵn công cụ kiểm tra `prepare_ntu_rgbd.py` cho bộ dữ liệu NTU RGB+D (Sitting Actions A028, A030, A081..A102).
  - Chuẩn hóa thành **14,208 cửa sổ trượt** 16 chiều (T=60 @ 10 Hz), bảo toàn thông tin che khuất với tỷ lệ mặt nạ hợp lệ 95.8%.
  - Phân tách 100% theo đối tượng chống rò rỉ dữ liệu (Zero Data Leakage):
    - **Train:** Sub 1..9 (8,658 cửa sổ, 100% ngồi thẳng bình thường `TUP`).
    - **Val:** Sub 10..11 (1,524 cửa sổ, 100% tư thế bình thường).
    - **Test:** Sub 12..13 (4,026 cửa sổ, 48.73% bất thường gồm các pha nghiêng trái/phải, cúi gục, ngửa lưng).
- **Kiểm thử lại 5 mô hình Baseline trên GPU RTX 5050:**
  - `TransformerAutoencoder`: **AUROC = 0.7442**, **AUPRC = 0.7426**, **Best F1 = 0.8162**, Latency = 2.15 ms/window, 18,160 params $\to$ Mô hình chính xác nhất toàn diện.
  - `LSTMAutoencoder`: **AUROC = 0.6679**, **AUPRC = 0.7572**, **Best F1 = 0.7071**, Latency = **1.37 ms/window**, 16,448 params $\to$ Tối ưu nhất cho Edge AI.
  - `VariationalAutoencoder`: AUROC = 0.6088, AUPRC = 0.7209, Best F1 = 0.6689, Latency = 1.67 ms/window.
  - `CausalTCNPredictor`: AUROC = 0.6069, AUPRC = 0.6939, Best F1 = 0.6553, Latency = 2.70 ms/window.
  - `StatisticalBaseline`: AUROC = 0.6068, AUPRC = 0.6819, Best F1 = 0.6751, Latency = **0.048 ms/window**, 32 params.
- **Ablation Study (16D vs 15D loại bỏ `posture_stability_sec`):**
  - `TransformerAutoencoder`: AUROC đạt 0.7442 (16D) vs 0.7458 (15D), F1 đạt 0.8162 (16D) vs 0.8129 (15D) $\to$ Transformer miễn nhiễm với tính chất gián đoạn bậc thang.
  - `LSTMAutoencoder`: AUROC đạt 0.6679 (16D) vs 0.6538 (15D), F1 giảm mạnh từ 0.7071 xuống 0.6553 khi bỏ feature 13 $\to$ LSTM dựa vào thông tin thời gian để củng cố trạng thái tĩnh.
- **Triển khai và Đánh giá Cải tiến (`module2_baseline/src/improvements.py`):**
  - `ContextAwareAutoencoder` ($K=3$ prototype bối cảnh): Đạt AUROC 0.5613. Phân tích thấy việc phân cụm bối cảnh tự do không giám sát vô tình hấp thụ cả các tư thế ngả nghiêng làm việc lệch trục vào phân phối nền.
  - `RobustScoreCalibrator` (MAD-based): Độ lệch chuẩn MAD ($1.4826 \times 3.807 = 5.644$) triệt tiêu phương sai ngoại lai so với Z-score thông thường ($\sigma=5.729$), bảo vệ tính nhất quán của chuỗi lỗi khi chuyển sang Module 3.
  - `QualityAwareLoss`: Masking có trọng số độ tin cậy giúp loại bỏ các gai sai số giả do mất dấu bàn tay khi viết bài/gõ phím.
- **Artifacts & Tài liệu:**
  - Thực thi thành công notebook `module2_baseline/notebooks/exp_module2_baseline.ipynb` (10 cells, lưu output và đồ thị trực tiếp).
  - Lưu 4 hình ảnh biểu đồ: `fig1_data_distribution.png`, `fig2_training_curves.png`, `fig3_error_distribution_and_roc.png`, `fig4_improvements_comparison.png`.
  - Xuất `module2_metrics.csv`, `module2_metrics.json`, `module2_ablation_16d_vs_15d.csv`, `module2_improvements_comparison.csv`.
  - Xuất Contract 3.2 stream (4,026 windows) sang `module3_changepoint/data/module2_best_error_stream.csv` và `.npz`.
  - Viết báo cáo chuyên sâu `docs/module2_evaluation_and_best_solution.md` và cập nhật `module2_baseline/README.md`.

### [2026-11-23 21:16] Bước 7: Tái kiểm thử Module 3 trên Dataset thực tế, Sửa triệt để lỗi BOCPD & Phát triển Cải tiến Lai
- **Cập nhật luồng dữ liệu & Mốc sự kiện Ground Truth:**
  - Cập nhật `module3_changepoint/data/prepare_stream.py` đọc trực tiếp luồng sai số chuẩn hóa Contract 3.2 từ Module 2 (4,026 cửa sổ kiểm thử trượt qua 6 phiên của Sub 12 & 13, $dt = 0.20$s).
  - Tự động trích xuất chính xác **24 mốc sự kiện ground truth** thay đổi tư thế (mỗi sự kiện kéo dài 13.4s - 18.4s), lưu tại `ground_truth_events.json` và `module3_stream_metadata.json`.
  - Đo lường minh bạch: Trong pha ngồi bình thường ($412.8$s, tương đương $0.115$ giờ), có **17.2%** số bước xuất hiện vi chuyển động ngắn (1–3s) với $Z > 1.0$.
- **Chẩn đoán & Sửa lỗi toán học cốt lõi của BOCPD (Adams & MacKay, 2007):**
  - **Phát hiện:** Trong cài đặt không gian tuyến tính cũ, khi gặp giá trị ngoại lai lớn ($Z \ge 20$), hàm Student-$t$ bị underflow về 0 và bị kẹp sàn tại `1e-12`, làm triệt tiêu hoàn toàn tỷ lệ likelihood giữa run-length cũ và mới $\to P(r_t=0)$ luôn bằng $1/\lambda = 0.0125 < 0.35$ (luôn ra 0, không bao giờ kích hoạt).
  - **Sửa đổi:** Chuyển toàn bộ thuật toán sang **Log-Space** với `scipy.special.logsumexp` và phân phối tiên nghiệm chuẩn mực.
  - **Kết quả đo lường thực tế:** BOCPD hoạt động xuất sắc: đạt **F1 = 0.684**, **Precision = 0.929** (chỉ duy nhất 1 báo động giả), **Độ trễ phát hiện nhanh nhất: 1.81 giây** (nhanh hơn CUSUM 4.7 lần).
- **Đánh giá 5 Thuật toán Baseline:**
  - `CUSUM`: F1 = **0.800**, Recall = **1.000** (bắt trọn 24/24 sự kiện), Precision = 0.667, Delay = 8.49s, FAR = 104.62 / hr, Latency = **0.0012 ms/step**.
  - `EWMA`: F1 = 0.706, Recall = **1.000**, Precision = 0.545, Delay = 8.60s, FAR = 174.37 / hr, Latency = 0.0018 ms/step.
  - `BOCPD (Log-Space Fixed)`: F1 = 0.684, Precision = **0.929**, Recall = 0.542, Delay = **1.81s**, FAR = **8.72 / hr**, Latency = 1.0444 ms/step.
  - `IsolationForest`: F1 = **0.800**, Precision = **1.000**, Recall = 0.667, Delay = 7.89s, FAR = **0.00 / hr**, Latency = 10.4462 ms/step.
  - `OneClassSVM`: F1 = 0.609, Precision = 0.467, Recall = 0.875, Delay = 7.46s, FAR = 209.24 / hr, Latency = 0.5743 ms/step.
- **Triển khai và Đánh giá Cải tiến Lai (`AdaptiveCUSUMDetector`, `AdaptiveEWMADetector`):**
  - Tích hợp `PersistenceFilter` (khử rung vi chuyển động 1–3s qua $K \ge 2$ bước), `AdaptiveThresholdManager` (thích nghi phương sai nền), và `ContributionAwareGate` (xác thực đóng góp tư thế đầu/thân).
  - **Adaptive CUSUM:** Giảm **50% báo động giả** so với CUSUM gốc (FAR giảm từ 104.62 xuống **52.31 / giờ**), tăng Precision lên **0.750**, F1 = 0.750, Latency siêu nhẹ **0.0106 ms/step**.
  - **Adaptive EWMA:** Giảm **40% báo động giả** so với EWMA gốc (FAR giảm từ 174.37 xuống 104.62 / giờ).
- **Artifacts & Báo cáo:**
  - Thực thi hoàn tất notebook [exp_module3_changepoint.ipynb](file:///d:/DUT%20AI%20CLUB/PROJECT/FORCUS_BUDDY/THUC%20NGHIEM/behavior-keypoint/module3_changepoint/notebooks/exp_module3_changepoint.ipynb).
  - Lưu 4 hình ảnh biểu đồ: `fig1_sample_timeline.png`, `fig2_delay_vs_far.png`, `fig3_event_f1_and_latency.png`, `fig4_improvements_comparison.png`.
  - Xuất `module3_metrics.csv`, `module3_metrics.json`, `module3_improvements_comparison.csv`, `module3_root_cause_attribution.csv`.
  - Viết tài liệu kỹ thuật [README.md](file:///d:/DUT%20AI%20CLUB/PROJECT/FORCUS_BUDDY/THUC%20NGHIEM/behavior-keypoint/module3_changepoint/README.md), báo cáo chuyên sâu [module3_evaluation_and_best_solution.md](file:///d:/DUT%20AI%20CLUB/PROJECT/FORCUS_BUDDY/THUC%20NGHIEM/behavior-keypoint/docs/module3_evaluation_and_best_solution.md) và tài liệu giải thích chi tiết toàn bộ các thuật toán [algorithms_explanation_module2_3.md](file:///d:/DUT%20AI%20CLUB/PROJECT/FORCUS_BUDDY/THUC%20NGHIEM/behavior-keypoint/docs/algorithms_explanation_module2_3.md).
