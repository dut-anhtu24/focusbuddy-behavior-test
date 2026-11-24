# MODULE 1: TRÍCH XUẤT ĐẶC TRƯNG & BẤT BIẾN HÌNH HỌC (GEOMETRIC INVARIANCE & KINEMATICS)

---

## 1. TỔNG QUAN & MỤC TIÊU
Trong hệ thống **FocusBuddy** (Robot Companion giám sát tư thế ngồi học và làm việc), **Module 1** đóng vai trò là tầng tiếp nhận đầu tiên (Ingestion Layer). Nhiệm vụ cốt lõi:
- Tiếp nhận luồng video/webcam từ camera đơn sắc/RGB ở tốc độ chuẩn **30 FPS**.
- Theo vết 19 điểm mốc giải phẫu phần thân trên (Upper-body landmarks) thông qua MediaPipe Pose.
- Khử hoàn toàn sai lệch hình học do khoảng cách xa gần (Scale Invariance) và vị trí ngồi lệch góc (Translation Invariance) bằng cách đưa về **Virtual Body Frame**.
- Đo đạc vi động học (Micro-movement Kinematics), động năng cựa quậy ($E_k$), và các chỉ số hình học định hướng đầu (Yaw Asymmetry Ratio, Pitch Drop).
- Nén luồng dữ liệu theo thời gian từ **30 FPS xuống 10 FPS** bằng kỹ thuật **Temporal Max-Pooling (3:1)** dựa trên cực đại động năng $E_k$, đảm bảo bắt trọn mọi xung động tức thời.
- Đóng gói vector đặc trưng **16 chiều chuẩn hóa** (@ 10 Hz) cung cấp trực tiếp cho cửa sổ trượt của **Module 2**.

---

## 2. KIẾN TRÚC PIPELINE NỘI BỘ MODULE 1

```
Camera 30 FPS / Video Stream
             │
             ▼
   [ 1. PoseTracker ]          ---> MediaPipe Pose (19 Upper-body Landmarks)
             │
             ▼
[ 2. GeometricNormalizer ]     ---> Virtual Body Frame: Origin = Vai giữa (0, 0), Scale = Độ rộng vai = 1.0
             │
             ▼
  [ 3. KinematicsEngine ]      ---> Vận tốc khớp chi ngoại vi v_t,j & Động năng cựa quậy Ek(t)
             │
             ▼
 [ 4. HeadPoseEstimator ]      ---> Yaw Ratio (đối xứng mũi-tai) & Pitch Drop (độ cao mũi so với vai)
             │
             ▼
[ 5. StabilityPresenceTimer ]  ---> Bộ bấm giờ ổn định tư thế (posture_stability_sec) & Tỷ lệ hiện diện (30 frames)
             │
             ▼
   [ 6. TemporalPooler ]       ---> Temporal Max-Pooling (3:1) tại argmax Ek --> Nén 30 FPS xuống 10 FPS
             │
             ▼
16-D Feature Vector @ 10 Hz    ---> Cung cấp vào bộ đệm trượt (60, 16) của Module 2
```

---

## 3. CƠ SỞ TOÁN HỌC & ĐẶC TẢ THUẬT TOÁN

### 3.1. Chuẩn Hóa Bất Biến Hình Học (Virtual Body Frame)
Để loại bỏ sự phụ thuộc vào khoảng cách người dùng tới camera (khoảng cách ngồi gần vs xa, ống kính zoom) và vị trí góc nhìn của webcam (camera đặt lệch sang trái hoặc phải màn hình):
- **Gốc tọa độ ảo (Virtual Origin):** Đặt tại trung điểm của hai khớp vai:
  $$\mathbf{O} = \frac{\mathbf{p}_{left\_shoulder} + \mathbf{p}_{right\_shoulder}}{2}$$
- **Thước đo tỉ lệ (Scale Gauge):** Khoảng cách Euclidean giữa hai mỏm vai với ngưỡng kẹp chống suy biến:
  $$S = \|\mathbf{p}_{right\_shoulder} - \mathbf{p}_{left\_shoulder}\|_2$$
  $$S_{clamped} = \max(S, \epsilon) \quad (\epsilon = 10^{-6})$$
- **Tọa độ chuẩn hóa:** Mọi điểm mốc $j$ được chiếu vào không gian mới:
  $$\mathbf{z}_{t, j} = \frac{\mathbf{p}_{t, j} - \mathbf{O}}{S_{clamped}}$$
  *Tính chất:* Trong không gian này, trung điểm hai vai luôn là $(0.0, 0.0)$, độ rộng hai vai luôn đồng nhất tuyệt đối bằng $1.0$ đơn vị, triệt tiêu hoàn toàn sai lệch tịnh tiến và tỉ lệ.

### 3.2. Vi Động Học & Động Năng Cựa Quậy ($E_k$)
Sự mệt mỏi, bồn chồn (fidgeting) phản ánh qua vận tốc của các chi ngoại vi:
- Tập khớp ngoại vi: $J_{ext} = \{\text{left\_wrist}, \text{right\_wrist}, \text{left\_elbow}, \text{right\_elbow}\}$.
- Vận tốc chuẩn hóa:
  $$\mathbf{v}_{t, j} = \frac{\mathbf{z}_{t, j} - \mathbf{z}_{t-1, j}}{\Delta t} \in \mathbb{R}^2$$
- Động năng vi chuyển động:
  $$E_k(t) = \frac{1}{|J_{ext}|} \sum_{j \in J_{ext}} \|\mathbf{v}_{t, j}\|_2^2$$
  - Khi tập trung ngồi yên: $E_k(t) \le 0.05$.
  - Khi rung lắc tay, gãi đầu, cựa quậy: $E_k(t) > 0.15$.

### 3.3. Chỉ Số Tư Thế Đầu Hình Học (Head Pose Proxies)
Không cần tải mô hình 3D Head Mesh nặng nề, Module 1 trích xuất:
- **Yaw Ratio (Ngoảnh mặt sang hai bên):** Dựa trên bất đối xứng khoảng cách từ mũi tới 2 tai:
  $$d_L = \|\mathbf{z}_{t, nose} - \mathbf{z}_{t, left\_ear}\|_2, \quad d_R = \|\mathbf{z}_{t, nose} - \mathbf{z}_{t, right\_ear}\|_2$$
  $$yaw\_ratio(t) = \frac{d_L - d_R}{d_L + d_R + \epsilon} \in [-1.0, 1.0]$$
  - Nhìn thẳng: $\approx 0.0$.
  - Ngoảnh đầu mất tập trung: $|yaw\_ratio| > 0.35$.
- **Pitch Drop (Cúi gục đầu):** Tọa độ dọc của mũi so với trung điểm vai:
  $$pitch\_drop(t) = z_{t, nose}^{(y)}$$
  - Ngồi thẳng bình thường: $\approx -0.45$ đến $-0.35$.
  - Cúi gập đầu sát bàn, ngủ gục: $>-0.15$.

### 3.4. Bộ Bấm Giờ Ổn Định & Tỷ Lệ Hiện Diện
- `posture_stability_sec(t)`: Thời gian liên tục duy trì ngồi tĩnh tại. Reset về $0.0$ nếu $E_k(t) > 0.15$ hoặc không phát hiện người; ngược lại cộng dồn $\Delta t$.
- `presence_ratio(t)`: Tỷ lệ số khung hình phát hiện người trong cửa sổ trượt 30 khung hình gần nhất ($1.0$ giây @ 30 FPS). Giá trị $< 0.5$ kích hoạt cảnh báo rời bàn.

### 3.5. Gộp Cực Đại Theo Thời Gian (Temporal Max-Pooling 3:1)
Nén chuỗi 30 FPS thành 10 FPS qua các khối 3 khung hình $\mathcal{B}_k = \{f_{3k}, f_{3k+1}, f_{3k+2}\}$:
$$f^* = \arg\max_{f \in \mathcal{B}_k} E_k(f)$$
Mẫu được chọn là khung hình có động năng lớn nhất trong khối 3 khung hình. Giải thuật này bảo toàn $100\%$ các đỉnh nhọn xung vi động học mà phép lấy mẫu cách quãng (decimation) hay lấy trung bình làm mất.

---

## 4. ĐẶC TẢ VECTOR ĐẶC TRƯNG 16 CHIỀU

| Index | Tên trường | Miền giá trị danh định | Ý nghĩa vật lý & Giám sát hành vi |
| :---: | :--- | :---: | :--- |
| `0` | `nose_x` | $[-0.5, 0.5]$ | Tọa độ ngang của mũi (nghiêng người sang hai bên) |
| `1` | `nose_y` | $[-0.8, 0.0]$ | Tọa độ dọc của mũi (độ cao đầu so với mức vai) |
| `2` | `left_wrist_x` | $[-1.5, 1.5]$ | Vị trí ngang cổ tay trái trong hệ quy chiếu vai |
| `3` | `left_wrist_y` | $[-0.5, 2.0]$ | Vị trí dọc cổ tay trái (chống cằm, để trên bàn) |
| `4` | `right_wrist_x` | $[-1.5, 1.5]$ | Vị trí ngang cổ tay phải trong hệ quy chiếu vai |
| `5` | `right_wrist_y` | $[-0.5, 2.0]$ | Vị trí dọc cổ tay phải |
| `6` | `left_elbow_x` | $[-1.2, 0.8]$ | Độ mở rộng khuỷu tay trái (dang tay sang bên) |
| `7` | `left_elbow_y` | $[-0.2, 1.5]$ | Độ cao khuỷu tay trái |
| `8` | `right_elbow_x` | $[-0.8, 1.2]$ | Độ mở rộng khuỷu tay phải |
| `9` | `right_elbow_y` | $[-0.2, 1.5]$ | Độ cao khuỷu tay phải |
| `10` | `kinetic_energy` ($E_k$) | $[0.0, +\infty)$ | Mức độ bồn chồn cựa quậy (tập trung $\le 0.05$, rung lắc $> 0.15$) |
| `11` | `yaw_ratio` | $[-1.0, 1.0]$ | Góc quay đầu sang trái ($<0$) hoặc phải ($>0$) |
| `12` | `pitch_drop` | $[-0.8, 0.2]$ | Độ cúi gục đầu xuống mặt bàn / gù lưng |
| `13` | `posture_stability_sec` | $[0.0, +\infty)$ | Số giây liên tục duy trì ngồi yên không cựa quậy |
| `14` | `presence_ratio` | $[0.0, 1.0]$ | Tỷ lệ hiện diện trước camera trong 30 frames gần nhất |
| `15` | `confidence_score` | $[0.0, 1.0]$ | Độ tin cậy trung bình của các điểm mốc từ MediaPipe |

---

## 5. KẾT QUẢ THỰC NGHIỆM & KIỂM CHỨNG

### 5.1. Kiểm Chứng Bất Biến Hình Học (Unit Tests)
- **Kiểm chứng Scale Invariance ($3\times$ zoom shift):**
  - Người ngồi gần (độ rộng vai 300 px) vs ngồi xa (độ rộng vai 100 px).
  - Độ lệch tọa độ cực đại giữa hai trạng thái: **$\Delta < 10^{-6}$** (Sai số $= 0.00e+00$).
- **Kiểm chứng Translation Invariance (Dịch chuyển vị trí):**
  - Ngồi trung tâm $(640, 360)$ vs dạt sang góc $(940, 560)$ ($\Delta x = +300$px, $\Delta y = +200$px).
  - Tọa độ trung điểm vai trong Virtual Body Frame: **$(0.0, 0.0)$**.
  - Sai số tọa độ tương đối: **$\Delta < 10^{-6}$**.

### 5.2. Đánh Giá Temporal Max-Pooling (3:1) vs Decimation
- Trên chuỗi thử nghiệm có chèn 4 gai nhọn cựa quậy ngắn (thời lượng 1 frame, $E_k > 0.35$):
  - **Naive Decimation (lấy mẫu cách quãng):** Bỏ sót toàn bộ gai nhọn (**Tỷ lệ mất mát $= 100\%$**), làm phẳng đặc trưng bất thường.
  - **Temporal Max-Pooling:** Bắt trọn vẹn $4/4$ gai nhọn (**Tỷ lệ bảo toàn $= 100\%$**), giữ nguyên đỉnh biên độ phục vụ Anomaly Detection ở Module 2.

### 5.3. Benchmark Độ Trễ & Thông Lượng (Latency & Throughput)
Đo đạc thực tế trên CPU (Python 3.13):

| Thành phần Module 1 | Độ trễ trung bình (ms) | Thông lượng (FPS) |
| :--- | :---: | :---: |
| `GeometricNormalizer` | 0.0036 ms | 279,000 FPS |
| `KinematicsEngine` | 0.0035 ms | 282,000 FPS |
| `HeadPoseEstimator` | 0.0201 ms | 49,700 FPS |
| `StabilityPresenceTimer` | 0.0014 ms | 732,000 FPS |
| `TemporalPooler (3:1)` | 0.0018 ms | 558,000 FPS |
| **Tổng Core Module 1 (trừ MediaPipe)** | **0.0304 ms** | **32,900 FPS** |

Kèm theo MediaPipe Pose (15 - 20 ms), hệ thống đạt từ **45 - 60 FPS**, vượt xa yêu cầu thời gian thực 30 FPS trên webcam thông thường.

---

## 6. HƯỚNG DẪN SỬ DỤNG (USAGE GUIDE)

### Chạy Unit Invariance Tests
```powershell
python -m unittest discover -s module1_extraction/tests -p "test_*.py"
```

### Chạy Notebook Thực Nghiệm
```powershell
jupyter notebook module1_extraction/notebooks/exp_module1_invariance.ipynb
```

### Chạy Demo Pipeline Toàn Diện (Module 1 -> Module 2 -> Module 3)
```powershell
python module1_extraction/demo_pipeline.py --source synthetic --frames 300
```
Video và biểu đồ kết quả sẽ được lưu tự động tại thư mục `module1_extraction/outputs/`.
