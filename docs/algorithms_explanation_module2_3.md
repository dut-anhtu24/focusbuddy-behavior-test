# TÀI LIỆU KỸ THUẬT: GIẢI THÍCH CHI TIẾT CÁC THUẬT TOÁN THỰC NGHIỆM TRONG MODULE 2 & MODULE 3

**Dự án:** FocusBuddy - Quan sát hành vi ngồi học/làm việc thông minh & Nhịp điệu nền cá nhân  
**Môi trường:** Python 3.13 / PyTorch CUDA trên GPU NVIDIA GeForce RTX 5050 (8GB VRAM)  
**Tọa độ workspace:** `D:\DUT AI CLUB\PROJECT\FORCUS_BUDDY\THUC NGHIEM\behavior-keypoint`  
**Ngày phát hành:** 23/11/2026  

---

## MỤC LỤC
1. [TỔNG QUAN LUỒNG DỮ LIỆU & KIẾN TRÚC 2 TẦNG (MODULE 2 $\to$ MODULE 3)](#1-tổng-quan-luồng-dữ-liệu--kiến-trúc-2-tầng)
2. [CÁC THUẬT TOÁN & MÔ HÌNH TRONG MODULE 2 (PERSONAL BASELINE LEARNING)](#2-các-thuật-toán--mô-hình-trong-module-2)
   - 2.1. [StatisticalBaseline (Chuẩn thống kê Mahalanobis/Z-score)](#21-statisticalbaseline)
   - 2.2. [LSTMAutoencoder (LSTM-AE)](#22-lstmautoencoder)
   - 2.3. [TransformerAutoencoder (Self-Attention Autoencoder)](#23-transformerautoencoder)
   - 2.4. [CausalTCNPredictor (Dilated Causal 1D-CNN)](#24-causaltcnpredictor)
   - 2.5. [VariationalAutoencoder (Seq-VAE)](#25-variationalautoencoder)
   - 2.6. [Các giải pháp cải tiến chuyên sâu của Module 2](#26-các-giải-pháp-cải-tiến-chuyên-sâu-của-module-2)
3. [CÁC THUẬT TOÁN & MÔ HÌNH TRONG MODULE 3 (CHANGE POINT DETECTION)](#3-các-thuật-toán--mô-hình-trong-module-3)
   - 3.1. [CUSUMDetector (Tabular Cumulative Sum)](#31-cusumdetector)
   - 3.2. [EWMADetector (Exponentially Weighted Moving Average)](#32-ewmadetector)
   - 3.3. [BOCPDDetector (Bayesian Online Change Point Detection in Log-Space)](#33-bocpddetector)
   - 3.4. [IsolationForestDetector (Rừng cô lập trên cửa sổ thống kê)](#34-isolationforestdetector)
   - 3.5. [OneClassSVMDetector (RBF-kernel Support Vector Frontier)](#35-oneclasssvmdetector)
   - 3.6. [Các giải pháp cải tiến chuyên sâu của Module 3](#36-các-giải-pháp-cải-tiến-chuyên-sâu-của-module-3)
4. [BẢNG TỔNG HỢP SO SÁNH TOÀN DIỆN & KHUYẾN NGHỊ TRIỂN KHAI](#4-bảng-tổng-hợp-so-sánh-toàn-diện)

---

## 1. TỔNG QUAN LUỒNG DỮ LIỆU & KIẾN TRÚC 2 TẦNG

Trong hệ thống FocusBuddy, hành vi ngồi học/làm việc được mô hình hóa qua kiến trúc phân tầng liên tục:

```mermaid
flowchart LR
    A["Module 1<br>(10 Hz 16-D Features)"] -->|"Sliding Window<br>(T=60, F=16)"| B["Module 2<br>(Personal Baseline)"]
    B -->|"Contract 3.2 Error Stream<br>(Normalized Z-score)"| C["Module 3<br>(Change Point Detection)"]
    C -->|"Contract 3.3 Event<br>(Trigger, Delay, Attribution)"| D["Module 4 & 5<br>(Cognitive State & Decision)"]
```

- **Module 2 (Personal Baseline Learning):** Tiếp nhận cửa sổ trượt $T = 60$ mẫu ($6.0$ giây @ 10 Hz) của vector đặc trưng 16 chiều. Mục tiêu là **học không giám sát phân phối nhịp điệu ngồi bình thường (Normal Rhythm)** của từng cá nhân trong giai đoạn đầu phiên làm việc, từ đó tính toán sai số tái tạo hoặc sai số dự đoán có tính đến mặt nạ che khuất (**Masked Error**).
- **Module 3 (Change Point Detection):** Tiếp nhận luồng sai số chuẩn hóa ($Z$-score) chuyển giao từ Module 2 theo thời gian thực ($5.0$ Hz, $dt = 0.20$s). Mục tiêu là **phát hiện sớm và chính xác các điểm gãy thay đổi trạng thái ngồi** (cúi gập người, vẹo cổ sang bên, ngả ngửa ra sau, bồn chồn cựa quậy), đồng thời **khử sạch các vi chuyển động ngắn (1–3s)** để không gây báo động giả làm phiền người dùng.

---

## 2. CÁC THUẬT TOÁN & MÔ HÌNH TRONG MODULE 2

### 2.1. StatisticalBaseline
* **Bản chất toán học:** Thuật toán phi học sâu (Non-deep Learning Benchmark) dựa trên ước lượng thống kê kỳ vọng và ma trận hiệp phương sai của tập dữ liệu huấn luyện chuẩn ($y=0$):
  $$\mu = \frac{\sum_{t} X_t \odot M_t}{\sum_{t} M_t}, \quad \sigma^2 = \frac{\sum_{t} (X_t - \mu)^2 \odot M_t}{\sum_{t} M_t}$$
  $$\Sigma = \text{Cov}(X_{valid}) + \epsilon I, \quad \Sigma^{-1} = \text{pinv}(\Sigma)$$
* **Cách tính sai số cửa sổ:**
  $$e_t^{raw} = \frac{1}{F} \sum_{f=1}^{F} \frac{\sum_{\tau=1}^{T} (X_{\tau, f} - \mu_f)^2 \cdot M_{\tau, f}}{\sum_{\tau=1}^{T} M_{\tau, f} + \epsilon}$$
* **Ưu điểm:** Cực nhẹ (**32 tham số**), độ trễ tính toán siêu tốc (**0.048 ms/window**), không cần tài nguyên GPU.
* **Nhược điểm:** Hoàn toàn tĩnh (Static Point-wise), xem các bước thời gian trong cửa sổ là độc lập, bỏ qua hoàn toàn chiều động học (Temporal Dynamics) và vận tốc chuyển động.
* **Kết quả thực nghiệm:** AUROC = **0.6068**, AUPRC = **0.6819**, Best F1 = **0.6751**.

---

### 2.2. LSTMAutoencoder (LSTM-AE)
* **Kiến trúc mạng:**
  - **Encoder:** 1 lớp `nn.LSTM(input_size=16, hidden_size=32, batch_first=True)`. Trích xuất vector trạng thái ẩn cuối cùng $h_T \in \mathbb{R}^{32}$, sau đó chiếu tuyến tính về không gian tiềm ẩn $z \in \mathbb{R}^{16}$.
  - **Decoder:** Nhân bản vector tiềm ẩn $z$ qua $T=60$ bước thời gian, đưa qua 1 lớp `nn.LSTM(input_size=16, hidden_size=32)` và lớp tuyến tính để tái tạo lại $\hat{X} \in \mathbb{R}^{B \times 60 \times 16}$.
* **Hàm mất mát (Masked MSE Loss):**
  $$\mathcal{L}_{MSE}(X, \hat{X}, M) = \frac{\sum_{b=1}^{B} \sum_{t=1}^{T} \sum_{f=1}^{F} (X_{b,t,f} - \hat{X}_{b,t,f})^2 \cdot M_{b,t,f}}{\sum_{b=1}^{B} \sum_{t=1}^{T} \sum_{f=1}^{F} M_{b,t,f} + \epsilon}$$
* **Cơ chế hoạt động:** Khi người dùng ngồi làm việc đúng tư thế chuẩn đã học trong tập Train, mạng nơ-ron tái tạo lại chuỗi với sai số rất nhỏ. Khi người dùng cúi gập lưng hoặc vẹo người, cấu trúc chuỗi bị biến dạng so với phân phối nền, khiến sai số tái tạo tăng vọt.
* **Ưu điểm:**
  - Cân bằng hoàn hảo giữa độ chính xác và độ trễ (**1.37 ms/window** trên GPU RTX 5050, ~3.2 ms trên CPU ARM).
  - Đạt **AUPRC cao nhất (0.7572)** trong tất cả các mô hình cơ sở.
  - Kích thước nhỏ gọn (**16,448 tham số**, chiếm khoảng 64 KB RAM).
* **Nhược điểm:** Cơ chế truyền trạng thái ẩn tuần tự nhạy cảm với các bước nhảy đột ngột của biến thời gian tích lũy.
* **Kết quả thực nghiệm:** AUROC = **0.6679**, AUPRC = **0.7572**, Best F1 = **0.7071**.

---

### 2.3. TransformerAutoencoder (Transformer-AE)
* **Kiến trúc mạng:**
  - **Positional Encoding:** Mã hóa vị trí hình sin (Sinusoidal Positional Encoding) cộng vào đặc trưng chiếu $d_{model} = 32$.
  - **Transformer Encoder:** 2 lớp Transformer với Multi-Head Attention ($h=4$ heads, $d_{k}=8$, $d_{ff}=64$, Dropout = 0.1).
  - **Bottleneck Projection:** Nén trung bình thời gian (Temporal Average Pooling) về vector tiềm ẩn $z \in \mathbb{R}^{16}$.
  - **Transformer Decoder:** 2 lớp Transformer Decoder giải mã từ $z$ kết hợp mã hóa vị trí để tái tạo $\hat{X} \in \mathbb{R}^{B \times 60 \times 16}$.
* **Cơ chế hoạt động:**
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
  Cơ chế Self-Attention cho phép mô hình tính toán mối tương quan trực tiếp giữa từng cặp thời điểm bất kỳ $(t_i, t_j)$ trong toàn bộ cửa sổ 6.0 giây. Ví dụ: Sự biến thiên của góc gục đầu `pitch_drop` được đối chiếu trực tiếp với vị trí cổ tay trên bàn học mà không bị suy hao gradient theo thời gian.
* **Ưu điểm:**
  - **Đạt hiệu năng phân biệt cao nhất toàn diện:** AUROC = **0.7442**, Best F1 = **0.8162**.
  - Khoảng cách phân tách sai số chuẩn hóa ($Z$-score) giữa trạng thái bình thường và bất thường rất sắc nét (ngưỡng tối ưu $Z^* = +3.312$).
  - **Kháng nhiễu bước nhảy bậc thang:** Hoàn toàn miễn nhiễm trước sự gián đoạn của biến tích lũy `posture_stability_sec`.
* **Nhược điểm:** Độ trễ tính toán đạt **2.15 ms/window** (cao hơn LSTM 1.57 lần do chi phí ma trận Attention $O(T^2)$).
* **Kết quả thực nghiệm:** AUROC = **0.7442**, AUPRC = **0.7426**, Best F1 = **0.8162**, 18,160 tham số.

---

### 2.4. CausalTCNPredictor (Dilated Causal 1D-CNN)
* **Kiến trúc mạng:**
  - Bao gồm 4 khối Temporal Residual Blocks với hệ số giãn nở tăng dần: $d \in \{1, 2, 4, 8\}$ và kích thước kernel $k=3$.
  - **Causal Padding:** Áp dụng đệm lệch trái $(k - 1) \cdot d$ phần tử, đảm bảo đầu ra tại thời điểm $t$ chỉ phụ thuộc vào các thời điểm quá khứ $1, \dots, t$, hoàn toàn không rò rỉ tương lai.
* **Bài toán tiếp cận:** Khác với Autoencoder (tái tạo toàn bộ cửa sổ $\hat{X}_{1:T}$), Causal TCN giải bài toán **Dự đoán bước tiếp theo (Autoregressive Prediction)**:
  $$\hat{x}_{t+1} = f_{\theta}(x_1, x_2, \dots, x_t)$$
  Sai số tính bằng khoảng cách dự đoán: $e_t = \frac{1}{T-1} \sum_{t=1}^{T-1} \|x_{t+1} - \hat{x}_{t+1}\|^2 \cdot M_{t+1}$.
* **Ưu điểm:** Tính toán tích chập song song cực nhanh trên phần cứng tăng tốc, mô hình hóa quan hệ nhân quả vật lý tự nhiên.
* **Nhược điểm:** Nhạy cảm cao với các rung lắc vi mô tự nhiên của bàn tay (khi gõ phím, di chuột), khiến sai số dự đoán tức thời dao động mạnh, kéo AUROC xuống mức **0.6069**.
* **Kết quả thực nghiệm:** AUROC = **0.6069**, AUPRC = **0.6939**, Best F1 = **0.6553**, Latency = **2.70 ms**, 16,176 tham số.

---

### 2.5. VariationalAutoencoder (Seq-VAE)
* **Kiến trúc mạng:**
  - **Encoder:** Mạng LSTM nén chuỗi thời gian thành hai vector tham số của phân phối tiềm ẩn: Vector trung bình $\mu_z \in \mathbb{R}^{16}$ và Vector log-phương sai $\log \sigma_z^2 \in \mathbb{R}^{16}$.
  - **Reparameterization Trick:** Để truyền đạo hàm qua phép lấy mẫu ngẫu nhiên:
    $$z = \mu_z + \sigma_z \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
  - **Decoder:** Mạng LSTM giải mã vector $z$ thành chuỗi tái tạo $\hat{X}$.
* **Hàm mất mát (Evidence Lower Bound - ELBO):**
  $$\mathcal{L}_{VAE} = \mathcal{L}_{MSE}(X, \hat{X}, M) + \beta \cdot D_{KL}\left(\mathcal{N}(\mu_z, \Sigma_z) \parallel \mathcal{N}(0, I)\right)$$
  $$D_{KL} = -\frac{1}{2} \sum_{j=1}^{d_z} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$
* **Ưu điểm:** Không gian tiềm ẩn trơn tru và liên tục, ngăn ngừa hiện tượng over-fitting dữ liệu nền.
* **Nhược điểm:** Ràng buộc phân phối chuẩn $\mathcal{N}(0, I)$ vô tình khiến mô hình dung nạp và làm mượt cả các tư thế nghiêng lệch nhẹ, làm giảm độ phân tách sai số bất thường (**AUROC = 0.6088**).
* **Kết quả thực nghiệm:** AUROC = **0.6088**, AUPRC = **0.7209**, Best F1 = **0.6689**, Latency = **1.67 ms**, 13,264 tham số.

---

### 2.6. Các giải pháp cải tiến chuyên sâu của Module 2 (`improvements.py`)

1. **ContextAwareAutoencoder (Multi-Prototype Normal Baseline):**
   - *Nguyên lý:* Người học thường chuyển đổi giữa các tư thế ngồi làm việc hợp lệ (ngồi thẳng gõ phím, cúi nhẹ đọc sách, ngả lưng suy nghĩ). Mô hình hóa phân phối chuẩn thành $K=3$ prototype decoder độc lập:
     $$E(X) = \min_{k \in \{1..K\}} \|X - \hat{X}_k\|^2 \odot M$$
   - *Bài học thực nghiệm:* Nếu không có nhãn bối cảnh giám sát ngoại sinh (Unsupervised Context Routing), một decoder sẽ vô tình học luôn cả các tư thế vẹo/gù lưng bất thường làm "bối cảnh hợp lệ", kéo AUROC giảm xuống **0.5613**. Do đó, chỉ kích hoạt khi có nhãn bối cảnh rõ ràng.
2. **RobustScoreCalibrator (MAD-based Calibration):**
   - *Nguyên lý:* Thay thế độ lệch chuẩn truyền thống ($\sigma$) bằng **Median Absolute Deviation (MAD)** để khử ảnh hưởng của các ngoại lai mép cửa sổ trong tập Validation:
     $$\text{MAD} = \text{median}\left(|e - \text{median}(e)|\right)$$
     $$e^{robust} = \frac{e - \text{median}}{1.4826 \cdot \text{MAD} + \epsilon}$$
   - *Hiệu quả:* Độ phân tán $\sigma = 5.729$ bị kéo lệch được thay bằng độ phân tán chuẩn tắc $1.4826 \times 3.807 = 5.644$, giúp chuỗi $Z$-score chuyển sang Module 3 có thang đo cực kỳ ổn định.
3. **QualityAwareLoss & StabilityVariableController:**
   - Nhân trọng số độ tin cậy `confidence_score` để chiết khấu điểm phạt khi bàn tay bị che khuất; nén hàm bão hòa $\tanh(t / 30.0)$ cho biến tích lũy để làm mượt bước nhảy reset.

---

## 3. CÁC THUẬT TOÁN & MÔ HÌNH TRONG MODULE 3

### 3.1. CUSUMDetector (Tabular Cumulative Sum)
* **Bản chất toán học:** Thuật toán kiểm soát quá trình thống kê kinh điển (Page, 1954). Tích lũy các độ lệch dương vượt mức chuẩn cho phép $k$:
  $$S_0 = 0$$
  $$S_t = \max\left(0, S_{t-1} + (e_t - k)\right)$$
  - Tham số tham chiếu: $k = 0.5$ (cho phép vi chuyển động nhỏ dưới 0.5 độ lệch chuẩn tự tiêu biến).
  - Ngưỡng kích hoạt: $h = 4.0$. Kích hoạt cảnh báo khi $S_t > h$.
* **Cơ chế Reset & Cooldown:** Ngay khi kích hoạt, $S_t$ được reset về $0.0$ và bộ đếm cooldown được kích hoạt trong $15$ bước ($3.0$s) để ngăn chặn phát cảnh báo lặp lại liên tục trong cùng một đợt gù lưng.
* **Ưu điểm:**
  - Tốc độ tính toán siêu tốc (**0.0012 ms/step** $\to$ gần 1 triệu bước/giây).
  - **Độ nhạy tuyệt đối: Recall = 1.000** (bắt trọn 24/24 sự kiện đổi trạng thái).
  - Event F1 đạt **0.800**.
* **Nhược điểm:** Nhạy cảm với các vi chuyển động ngắn (1–3s) trong pha ngồi bình thường, sinh ra 12 báo động giả ($FAR = 104.62 / \text{hr}$).

---

### 3.2. EWMADetector (Exponentially Weighted Moving Average)
* **Bản chất toán học:** Bộ lọc trung bình trượt làm mượt theo trọng số lũy thừa của Roberts (1959):
  $$Z_0 = \mu_0 = 0$$
  $$Z_t = \lambda e_t + (1 - \lambda) Z_{t-1}$$
  - Hệ số làm mượt: $\lambda = 0.15$ (đặt trọng số cao hơn vào lịch sử gần để lọc rung lắc tức thời).
* **Giới hạn kiểm soát trên động (Dynamic Upper Control Limit - UCL):**
  $$UCL_t = \mu_0 + L \cdot \sigma_0 \sqrt{\frac{\lambda}{2 - \lambda} \left[1 - (1 - \lambda)^{2t}\right]}$$
  Kích hoạt cảnh báo khi $Z_t > UCL_t$ (với $L = 2.6$).
* **Ưu điểm:** Lọc phẳng nhiễu trắng rất tốt, độ trễ tính toán cực thấp (**0.0018 ms/step**), bắt trọn **Recall = 1.000**.
* **Nhược điểm:** Do quán tính trượt của bộ lọc $Z_t$, tín hiệu sau khi sự kiện kết thúc vẫn cần thời gian suy giảm, dẫn đến số lần kích hoạt giả tăng lên 20 lần ($FAR = 174.37 / \text{hr}$).
* **Kết quả thực nghiệm:** F1 = **0.706**, Precision = **0.545**, Recall = **1.000**, Delay = **8.60 s**.

---

### 3.3. BOCPDDetector (Bayesian Online Change Point Detection in Log-Space)
* **Bản chất toán học (Adams & MacKay, 2007):** Mô hình hóa đệ trình xác suất hậu nghiệm của độ dài đoạn chạy hiện tại $r_t \in \mathbb{N}$ (thời gian đã trôi qua kể từ điểm gãy gần nhất):
  $$P(r_t \mid x_{1:t}) \propto P(r_t, x_{1:t})$$
  - Xác suất phát triển đoạn chạy cũ: $P(r_t = r_{t-1} + 1, x_{1:t}) = P(r_{t-1}, x_{1:t-1}) \cdot \pi_t^{(r)} \cdot (1 - H)$
  - Xác suất đổi trạng thái mới ($r_t = 0$): $P(r_t = 0, x_{1:t}) = \sum_{r_{t-1}} P(r_{t-1}, x_{1:t-1}) \cdot H \cdot \pi_t^{(0)}$
  - Với Hazard không đổi: $H = 1/\lambda$ ($\lambda = 60$). Phân phối dự báo $\pi_t$ tuân theo phân phối Student-$t$ của mô hình liên hợp Normal-Inverse-Gamma.
* **Đột phá sửa lỗi trong Log-Space:** Toàn bộ thuật toán được thực thi trong không gian logarithm với `scipy.special.logsumexp`, loại bỏ hoàn toàn hiện tượng triệt tiêu likelihood khi gặp ngoại lai lớn (vốn khiến BOCPD bị đứng score ở lần chạy cũ).
* **Ưu điểm vượt trội:**
  - **Độ trễ phát hiện nhanh nhất toàn bộ hệ thống:** Chỉ **1.81 giây** kể từ khi người dùng bắt đầu đổi tư thế (nhanh hơn CUSUM 4.7 lần).
  - **Độ tin cậy cực cao:** Precision đạt **0.929** (chỉ có duy nhất 1 lần báo động giả trong toàn bộ 6 phiên kiểm thử, $FAR = \mathbf{8.72 / hr}$).
* **Nhược điểm:** Chi phí tính toán là **1.044 ms/step** (do phải tính hàm mật độ Student-$t$ trên mảng độ dài đoạn chạy tối đa 150 phần tử), cao hơn CUSUM nhưng vẫn hoàn toàn đáp ứng thời gian thực $\le 200$ ms.
* **Kết quả thực nghiệm:** F1 = **0.684**, Precision = **0.929**, Delay = **1.81 s**, FAR = **8.72 / hr**.

---

### 3.4. IsolationForestDetector (Rừng cô lập trên cửa sổ thống kê)
* **Bản chất toán học:** Thuật toán học máy không giám sát của Liu et al. (2008). Hoạt động trực tiếp trên 32 đặc trưng thống kê cửa sổ (Mean và Std của 16 đặc trưng trong 6.0 giây):
  - Xây dựng tập hợp 100 cây cô lập (iTrees). Tại mỗi nút, chọn ngẫu nhiên một đặc trưng và một điểm cắt ngẫu nhiên trong dải giá trị.
  - Điểm bất thường (Anomaly Score):
    $$s(x, n) = 2^{-\frac{\mathbb{E}(h(x))}{c(n)}}$$
    Trong đó $h(x)$ là độ dài đường dẫn từ gốc tới nút lá, $c(n)$ là độ dài đường dẫn trung bình của cây nhị phân tìm kiếm thất bại.
* **Ưu điểm:**
  - **Không có báo động giả nào trên tập test:** Precision đạt **1.000**, $FAR = \mathbf{0.00 / hr}$.
  - Đạt Event F1 cao nhất (**0.800**).
* **Nhược điểm:** Độ trễ tính toán lớn nhất (**10.45 ms/step**) do phải trích xuất thống kê và duyệt qua 100 cây quyết định trên từng bước trượt; Recall đạt 0.667 (bỏ sót 8 sự kiện có biên độ lệch nhẹ).
* **Kết quả thực nghiệm:** F1 = **0.800**, Precision = **1.000**, Recall = **0.667**, Delay = **7.89 s**, FAR = **0.00 / hr**.

---

### 3.5. OneClassSVMDetector (RBF-kernel Support Vector Frontier)
* **Bản chất toán học (Schölkopf et al., 2001):** Chiếu 32 đặc trưng thống kê cửa sổ vào không gian đặc trưng Hilbert vô hạn chiều qua nhân phi tuyến RBF:
  $$K(x, x') = \exp\left(-\gamma \|x - x'\|^2\right)$$
  Tìm siêu phẳng phân tách cực đại hóa khoảng cách từ gốc tọa độ tới tập điểm huấn luyện bình thường:
  $$\min_{w, \xi, \rho} \frac{1}{2} \|w\|^2 + \frac{1}{\nu N} \sum_{i=1}^{N} \xi_i - \rho \quad \text{s.t.} \quad \langle w, \Phi(x_i) \rangle \ge \rho - \xi_i$$
* **Ưu điểm:** Bắt được các hình thái phân bố phi tuyến đa chiều phức tạp mà không cần giả định phân phối chuẩn.
* **Nhược điểm:** Rất nhạy cảm với các vi rung động ở vùng biên lề $\nu = 0.12$, dẫn đến tỷ lệ báo động giả cao nhất (**24 báo động giả**, $FAR = 209.24 / \text{hr}$).
* **Kết quả thực nghiệm:** F1 = **0.609**, Precision = **0.467**, Recall = **0.875**, Delay = **7.46 s**, Latency = **0.574 ms**.

---

### 3.6. Các giải pháp cải tiến chuyên sâu của Module 3 (`improvements.py`)

1. **PersistenceFilter (Bộ lọc độ bền & Khử rung vi chuyển động):**
   - *Nguyên lý:* Chỉ xác nhận một điểm gãy khi điều kiện sai số vượt ngưỡng duy trì liên tục qua ít nhất $K \ge 2$ bước ($0.4$s) hoặc $K \ge 3$ bước ($0.6$s). Nếu tín hiệu trở về bình thường trong $R \ge 2$ bước, bộ đếm bị reset.
   - *Tác dụng:* Triệt tiêu hoàn toàn các gai xung động ngắn 1–3s do người học vô thức vươn tay gõ phím hay chỉnh ghế.
2. **AdaptiveThresholdManager (Ngưỡng thích nghi phương sai nền):**
   - *Nguyên lý:* Cập nhật trung bình động $\mu_t$ và độ phân tán $\text{MAD}_t$ của người dùng trong các pha ngồi bình thường:
     $$h_t = \mu_t + L \cdot (1.4826 \cdot \text{MAD}_t)$$
   - *Tác dụng:* Tự động nới lỏng ngưỡng khi người dùng có phong cách làm việc cử động nhiều, siết chặt ngưỡng khi người dùng ngồi rất tĩnh tại.
3. **ContributionAwareGate (Cổng xác thực đóng góp tư thế):**
   - *Nguyên lý:* Phân tích mảng `feature_contributions`. Tính tỷ lệ sai số đến từ các khớp tư thế trung tâm (`pitch_drop`, `yaw_ratio`, `nose_y`):
     $$\text{ratio}_{posture} = \frac{\sum_{j \in \{1, 11, 12, 13\}} \text{contrib}_j}{\sum_{j=0}^{15} \text{contrib}_j + \epsilon}$$
     Nếu $\text{ratio}_{posture} < 20\%$, gai sai số được kết luận là do cử động bàn tay/cổ tay đơn lẻ và bị chặn lại.
4. **AdaptiveCUSUMDetector (Biến thể lai tối ưu):**
   - Tích hợp toàn diện Tabular CUSUM + PersistenceFilter + AdaptiveThresholdManager + ContributionAwareGate.
   - *Hiệu quả thực tế:* **Cắt giảm 50% báo động giả** so với CUSUM gốc (FAR giảm từ 104.62 xuống **52.31 / giờ**), tăng Precision lên **0.750**, F1 đạt **0.750**, độ trễ bước siêu nhẹ chỉ **0.0106 ms/step**.

---

## 4. BẢNG TỔNG HỢP SO SÁNH TOÀN DIỆN & KHUYẾN NGHỊ TRIỂN KHAI

### 4.1. Bảng so sánh tổng hợp các thuật toán Module 2 và Module 3

| Module | Thuật toán / Mô hình | Độ chính xác (AUROC / F1) | Tốc độ / Latency | Ưu điểm cốt lõi | Nhược điểm chính | Đánh giá kiến trúc |
|:---:|---|:---:|:---:|---|---|---|
| **M2** | `StatisticalBaseline` | AUROC: 0.6068 | **0.048 ms** | Siêu nhẹ (32 tham số), không cần GPU | Bỏ qua động học chuỗi thời gian | Thích hợp cho vi điều khiển cấp thấp |
| **M2** | `LSTMAutoencoder` | AUPRC: **0.7572** | **1.371 ms** | AUPRC cao nhất, cân bằng latency/RAM | Nhạy với biến tích lũy bậc thang | **Lựa chọn số 1 cho Edge AI / Robot nhúng** |
| **M2** | `TransformerAutoencoder` | AUROC: **0.7442** | 2.153 ms | Phân biệt tư thế sắc nét nhất toàn diện | Chi phí ma trận Attention cao hơn | **Lựa chọn số 1 cho Workstation / PC học tập** |
| **M2** | `CausalTCNPredictor` | AUROC: 0.6069 | 2.700 ms | Dự đoán nhân quả song song hóa tốt | Nhạy với rung lắc vi mô bàn tay | Cần thêm cơ chế làm mượt đầu ra |
| **M2** | `VariationalAutoencoder` | AUROC: 0.6088 | 1.671 ms | Không gian tiềm ẩn trơn tru | Dung nạp cả các tư thế lệch nhẹ | Cần tinh chỉnh lại hệ số $\beta$-VAE |
| **M3** | `CUSUM (Gốc)` | Event F1: **0.800** | **0.0012 ms** | Recall 100% (bắt trọn 24 sự kiện) | Báo động giả cao (104 / hr) do vi chuyển động | Cần kết hợp thêm bộ lọc khử rung |
| **M3** | `AdaptiveCUSUM (Cải tiến)`| Event F1: 0.750 | 0.0106 ms | **Giảm 50% báo động giả (52 / hr)**, Precision 0.75 | Trễ phát hiện tăng nhẹ (11.9s) | **Lựa chọn số 1 cho Pipeline FocusBuddy** |
| **M3** | `BOCPD (Log-Space Fixed)` | Precision: **0.929** | 1.0444 ms | **Phản ứng nhanh nhất (1.81s)**, chỉ 1 báo động giả | Recall đạt 54.2% | **Lựa chọn số 1 cho Can thiệp tư thế tức thì** |
| **M3** | `IsolationForest` | Precision: **1.000** | 10.4462 ms | Tuyệt đối không báo động giả ($FAR = 0$) | Tốn CPU nhất, Recall 66.7% | Phù hợp cho giám sát dài hạn trên PC |
| **M3** | `OneClassSVM` | Event F1: 0.609 | 0.5743 ms | Mô hình hóa biên phi tuyến đa chiều | Quá gắt, FAR cao nhất (209 / hr) | Không khuyến nghị cho môi trường vi cử động |

---

### 4.2. Khuyến nghị phối hợp theo kiến trúc phần cứng

1. **Kịch bản Edge AI / Thiết bị thông minh để bàn (Raspberry Pi 4 / Jetson Orin / ARM Cortex-A72):**
   - **Tầng học nền (Module 2):** `LSTMAutoencoder (16D)` kết hợp `RobustScoreCalibrator` (MAD).
   - **Tầng phát hiện điểm gãy (Module 3):** `AdaptiveCUSUMDetector`.
   - **Tổng độ trễ pipeline:** $\approx 3.2\text{ ms} + 0.01\text{ ms} \approx 3.21\text{ ms/bước}$ (tiêu thụ dưới 2% tải CPU của 1 lõi ARM).
2. **Kịch bản Workstation / Laptop học tập cá nhân (GPU RTX / Intel Core Ultra iGPU):**
   - **Tầng học nền (Module 2):** `TransformerAutoencoder (16D)`.
   - **Tầng phát hiện điểm gãy (Module 3):** `AdaptiveCUSUMDetector` hoặc `BOCPDDetector` (chế độ phản hồi nhanh trong 1.8 giây).
   - **Tổng độ trễ pipeline:** $\approx 2.15\text{ ms} + 0.01\text{ ms} \approx 2.16\text{ ms/bước}$, đảm bảo độ chính xác phân tách tư thế cao nhất.
