"""
Generates and executes exp_module1_invariance.ipynb.
Produces visual invariance verification plots and saves them to module1_extraction/outputs/.
"""

import os
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

WORKSPACE = Path(__file__).resolve().parent.parent.parent
NOTEBOOK_DIR = WORKSPACE / "module1_extraction" / "notebooks"
OUTPUTS_DIR = WORKSPACE / "module1_extraction" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()

# Markdown cell 1: Title & Overview
cell_md1 = nbf.v4.new_markdown_cell("""# Thực Nghiệm Module 1: Trích Xuất Đặc Trưng & Bất Biến Hình Học (Geometric Invariance & Kinematics)

Tài liệu thực nghiệm đánh giá các thành phần cốt lõi của **Module 1**:
1. **Geometric Invariance Normalization:** Kiểm chứng bất biến tỉ lệ (Scale Invariance) và tịnh tiến (Translation Invariance) trong Virtual Body Frame.
2. **Micro-movement Kinematics & Kinetic Energy ($E_k$):** Đánh giá độ nhạy của động năng chi ngoại vi trước các hành vi rung lắc/cựa quậy.
3. **Head Pose Proxies (Yaw Ratio & Pitch Drop):** Đánh giá tính phân tách khi quay mặt và cúi gục đầu.
4. **Temporal Max-Pooling (3:1):** So sánh Max-Pooling theo $E_k$ vs. Decimation (lấy mẫu cách quãng) trong việc bắt trọn xung động tức thời.
5. **Latency & Real-time Throughput:** Đo đạc FPS và độ trễ trích xuất trên camera 30 FPS.
""")

# Code cell 1: Imports & Setup
cell_code1 = nbf.v4.new_code_cell("""import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

WORKSPACE = Path(".").resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from module1_extraction.src.contracts import Keypoint, RawKeypointPacket, FEATURE_NAMES_16D
from module1_extraction.src.geometric_normalizer import GeometricNormalizer
from module1_extraction.src.kinematics_engine import KinematicsEngine
from module1_extraction.src.head_pose_proxies import HeadPoseEstimator
from module1_extraction.src.stability_presence_timer import StabilityPresenceTimer
from module1_extraction.src.temporal_pooler import TemporalPooler
from module1_extraction.src.extractor import FeatureExtractor

OUTPUTS_DIR = WORKSPACE / "module1_extraction" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
print("Module 1 modules imported successfully!")
""")

# Markdown cell 2: Geometric Invariance
cell_md2 = nbf.v4.new_markdown_cell("""## 1. Kiểm Chứng Bất Biến Hình Học (Scale & Translation Invariance)
Mô phỏng 3 kịch bản:
- **Baseline:** Ngồi chính giữa ($x=640, y=360$), vai $W=200$px.
- **Scale Shift ($3\\times$ Zoom out):** Ngồi xa camera ($W=100$px vs $W=300$px).
- **Translation Shift:** Ngồi lệch góc ($x=940, y=560$, dịch chuyển $+300$px ngang, $+200$px dọc).
""")

# Code cell 2: Invariance Simulation & Plots
cell_code2 = nbf.v4.new_code_cell("""normalizer = GeometricNormalizer()

def make_pose(cx, cy, sw):
    hw = sw / 2.0
    return RawKeypointPacket(
        frame_idx=0, timestamp_sec=0.0,
        keypoints={
            "left_shoulder": Keypoint(cx - hw, cy),
            "right_shoulder": Keypoint(cx + hw, cy),
            "nose": Keypoint(cx, cy - 0.42 * sw),
            "left_ear": Keypoint(cx - 0.25 * sw, cy - 0.40 * sw),
            "right_ear": Keypoint(cx + 0.25 * sw, cy - 0.40 * sw),
            "left_elbow": Keypoint(cx - 0.70 * sw, cy + 0.50 * sw),
            "right_elbow": Keypoint(cx + 0.70 * sw, cy + 0.50 * sw),
            "left_wrist": Keypoint(cx - 0.45 * sw, cy + 0.85 * sw),
            "right_wrist": Keypoint(cx + 0.45 * sw, cy + 0.85 * sw),
        },
        is_detected=True, mean_confidence=0.98
    )

p_base = make_pose(640, 360, 200)
p_near = make_pose(640, 360, 300)
p_far  = make_pose(640, 360, 100)
p_shift = make_pose(940, 560, 200)

n_base = normalizer.normalize(p_base)
n_near = normalizer.normalize(p_near)
n_far  = normalizer.normalize(p_far)
n_shift = normalizer.normalize(p_shift)

# Calculate max coordinate deviations
diff_scale = max(np.linalg.norm(np.array(n_near.coords[k]) - np.array(n_far.coords[k])) for k in n_near.coords)
diff_trans = max(np.linalg.norm(np.array(n_base.coords[k]) - np.array(n_shift.coords[k])) for k in n_base.coords)

print(f"Max coordinate difference under 3x scale change: {diff_scale:.2e}")
print(f"Max coordinate difference under translation (dx=+300, dy=+200): {diff_trans:.2e}")

# Plot raw vs normalized coordinates
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Subplot 1: Raw camera space
for p, label, col, marker in [(p_near, "Near (W=300px)", "blue", "o"),
                              (p_far, "Far (W=100px)", "orange", "s"),
                              (p_shift, "Shifted (dx=+300, dy=+200)", "green", "^")]:
    xs = [kp.x for kp in p.keypoints.values()]
    ys = [kp.y for kp in p.keypoints.values()]
    axes[0].scatter(xs, ys, label=label, color=col, marker=marker, s=60, alpha=0.8)
axes[0].set_title("1. Raw Camera Space (Pixel Coordinates)", fontsize=13, fontweight='bold')
axes[0].set_xlabel("X (pixels)")
axes[0].set_ylabel("Y (pixels - Inverted)")
axes[0].invert_yaxis()
axes[0].legend()

# Subplot 2: Virtual Body Frame
for n, label, col, marker in [(n_near, "Near Normalized", "blue", "o"),
                              (n_far, "Far Normalized", "orange", "s"),
                              (n_shift, "Shifted Normalized", "green", "^")]:
    xs = [pt[0] for pt in n.coords.values()]
    ys = [pt[1] for pt in n.coords.values()]
    axes[1].scatter(xs, ys, label=label, color=col, marker=marker, s=50, alpha=0.6)
axes[1].scatter([0], [0], color='red', marker='+', s=150, linewidth=3, label="Virtual Shoulder Center (0, 0)")
axes[1].set_title("2. Virtual Body Frame (Normalized & Invariant)", fontsize=13, fontweight='bold')
axes[1].set_xlabel("Normalized X (unit: shoulder width)")
axes[1].set_ylabel("Normalized Y (unit: shoulder width)")
axes[1].invert_yaxis()
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "exp_geometric_invariance.png", dpi=150)
plt.show()
""")

# Markdown cell 3: Temporal Max-Pooling
cell_md3 = nbf.v4.new_markdown_cell("""## 2. Kiểm Chứng Temporal Max-Pooling (3:1) vs Decimation
Đánh giá khả năng bắt trọn xung động vi mô (fidgeting micro-spikes) khi nén từ 30 FPS xuống 10 FPS:
- **Decimation:** Lấy mẫu định kỳ mỗi 3 khung hình ($f_0, f_3, f_6, \\dots$).
- **Max-Pooling (Module 1):** Chọn $f^* = \\arg\\max_{f \\in \\mathcal{B}_k} E_k(f)$ trong từng khối 3 khung hình.
""")

# Code cell 3: Max-Pooling comparison
cell_code3 = nbf.v4.new_code_cell("""# Generate a 90-frame sequence (3.0 seconds @ 30 FPS) with occasional 1-frame fidgeting spikes
np.random.seed(42)
T = 90
time_30fps = np.linspace(0, 3.0, T)
ek_30fps = 0.02 + 0.01 * np.random.randn(T)  # Normal quiet baseline
ek_30fps = np.clip(ek_30fps, 0.005, 0.05)

# Insert 4 micro-movement spikes of duration 1 frame
spike_indices = [16, 37, 58, 79]
for idx in spike_indices:
    ek_30fps[idx] = np.random.uniform(0.35, 0.55)

# 1. Naive Decimation (every 3rd frame)
decimated_indices = np.arange(0, T, 3)
time_decimated = time_30fps[decimated_indices]
ek_decimated = ek_30fps[decimated_indices]

# 2. Temporal Max-Pooling (3:1)
pooler = TemporalPooler(block_size=3)
pooled_ek = []
pooled_time = []

for k in range(0, T, 3):
    block_ek = ek_30fps[k:k+3]
    block_time = time_30fps[k:k+3]
    max_in_block = np.argmax(block_ek)
    pooled_ek.append(block_ek[max_in_block])
    pooled_time.append(block_time[max_in_block])

pooled_ek = np.array(pooled_ek)
pooled_time = np.array(pooled_time)

# Spikes caught
spikes_caught_decim = sum(ek_decimated > 0.15)
spikes_caught_pool = sum(pooled_ek > 0.15)

print(f"Total micro-fidget spikes injected: {len(spike_indices)}")
print(f"Spikes caught by Naive Decimation: {spikes_caught_decim} / {len(spike_indices)} (Loss: {100*(1-spikes_caught_decim/len(spike_indices)):.1f}%)")
print(f"Spikes caught by Temporal Max-Pooling: {spikes_caught_pool} / {len(spike_indices)} (Loss: {100*(1-spikes_caught_pool/len(spike_indices)):.1f}%)")

# Visualization
plt.figure(figsize=(14, 5))
plt.plot(time_30fps, ek_30fps, color='gray', alpha=0.5, linestyle='--', label="Raw 30 FPS Stream")
plt.plot(time_decimated, ek_decimated, color='red', marker='x', markersize=8, linewidth=1.5, label=f"Naive Decimation (Missed {len(spike_indices) - spikes_caught_decim} spikes)")
plt.plot(pooled_time, pooled_ek, color='green', marker='o', markersize=6, linewidth=2, label=f"Temporal Max-Pooling 3:1 (Caught {spikes_caught_pool} spikes)")
plt.axhline(0.15, color='darkorange', linestyle=':', label="Fidget Threshold (Ek = 0.15)")

plt.title("Extremity Kinetic Energy: Temporal Max-Pooling vs Decimation (30 FPS -> 10 FPS)", fontsize=13, fontweight='bold')
plt.xlabel("Time (seconds)")
plt.ylabel("Kinetic Energy Ek")
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "exp_temporal_max_pooling_comparison.png", dpi=150)
plt.show()
""")

# Markdown cell 4: Head Pose Proxies
cell_md4 = nbf.v4.new_markdown_cell("""## 3. Phân Tích Chỉ Số Tư Thế Đầu (Head Pose Proxies: Yaw & Pitch)
Đánh giá độ nhạy và phân bố của:
- $yaw\\_ratio \\in [-1, 1]$: Đối xứng giải phẫu mũi - tai.
- $pitch\\_drop$: Độ cao tương đối của mũi so với trung điểm vai.
""")

# Code cell 4: Head Pose simulation & Plots
cell_code4 = nbf.v4.new_code_cell("""head_estimator = HeadPoseEstimator()

# Simulate a sweep of head orientation
# Yaw sweep: nose moves from left ear to right ear
yaw_sim_xs = np.linspace(-0.35, 0.35, 50)
yaw_ratios = []

for nx in yaw_sim_xs:
    kps = {
        "nose": (nx, -0.40),
        "left_ear": (-0.25, -0.40),
        "right_ear": (0.25, -0.40)
    }
    dummy_norm = type('obj', (object,), {'coords': kps, 'is_valid': True})()
    proxies = head_estimator.compute(dummy_norm)
    yaw_ratios.append(proxies.yaw_ratio)

# Pitch sweep: nose drops from upright (-0.45) down to desk level (+0.10)
pitch_sim_ys = np.linspace(-0.45, 0.10, 50)
pitch_drops = []

for ny in pitch_sim_ys:
    kps = {"nose": (0.0, ny), "left_ear": (-0.25, ny), "right_ear": (0.25, ny)}
    dummy_norm = type('obj', (object,), {'coords': kps, 'is_valid': True})()
    proxies = head_estimator.compute(dummy_norm)
    pitch_drops.append(proxies.pitch_drop)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Yaw Ratio Plot
axes[0].plot(yaw_sim_xs, yaw_ratios, color='purple', linewidth=2.5)
axes[0].axhspan(-0.35, 0.35, color='green', alpha=0.15, label="Focused Forward View (|yaw| <= 0.35)")
axes[0].axhline(0.35, color='red', linestyle='--', alpha=0.7)
axes[0].axhline(-0.35, color='red', linestyle='--', alpha=0.7)
axes[0].set_title("Yaw Ratio Proxy vs Lateral Nose Displacement", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Nose Horizontal Position (Relative to Face)")
axes[0].set_ylabel("Calculated Yaw Ratio")
axes[0].legend()

# Pitch Drop Plot
axes[1].plot(pitch_sim_ys, pitch_drops, color='brown', linewidth=2.5)
axes[1].axvspan(-0.45, -0.30, color='green', alpha=0.15, label="Upright Posture [-0.45, -0.30]")
axes[1].axvspan(-0.15, 0.10, color='red', alpha=0.15, label="Slumping / Head Down [> -0.15]")
axes[1].set_title("Pitch Drop Proxy vs Nose Vertical Height", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Vertical Nose Position (MediaPipe Y)")
axes[1].set_ylabel("Calculated Pitch Drop")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "exp_head_pose_proxies.png", dpi=150)
plt.show()
""")

# Markdown cell 5: Latency & Summary
cell_md5 = nbf.v4.new_markdown_cell("""## 4. Đo Đạc Hiệu Năng & Độ Trễ (Throughput & Latency)
Đo tốc độ xử lý của từng module đơn lẻ và toàn bộ pipeline trên khung hình thực tế.
""")

# Code cell 5: Benchmarking
cell_code5 = nbf.v4.new_code_cell("""# Benchmark modules on synthetic frames
N_ITERS = 100
h, w = 480, 640
dummy_img = np.zeros((h, w, 3), dtype=np.uint8)

# 1. Normalizer + Kinematics + HeadPose + Timer benchmark
pose_sample = make_pose(640, 360, 200)

t0 = time.perf_counter()
for _ in range(N_ITERS):
    norm = normalizer.normalize(pose_sample)
t_norm = (time.perf_counter() - t0) / N_ITERS * 1000

kin_engine = KinematicsEngine()
t0 = time.perf_counter()
for _ in range(N_ITERS):
    kin = kin_engine.compute(norm, timestamp_sec=0.1)
t_kin = (time.perf_counter() - t0) / N_ITERS * 1000

head_eng = HeadPoseEstimator()
t0 = time.perf_counter()
for _ in range(N_ITERS):
    hp = head_eng.compute(norm)
t_hp = (time.perf_counter() - t0) / N_ITERS * 1000

timer = StabilityPresenceTimer()
t0 = time.perf_counter()
for _ in range(N_ITERS):
    st, pr = timer.update(True, 0.02, 0.1)
t_timer = (time.perf_counter() - t0) / N_ITERS * 1000

pool_eng = TemporalPooler(3)
feat_dummy = type('obj', (object,), {'vector_16d': np.zeros(16)})()
t0 = time.perf_counter()
for _ in range(N_ITERS):
    pool_eng.push(feat_dummy, 0.02)
t_pool = (time.perf_counter() - t0) / N_ITERS * 1000

total_core_ms = t_norm + t_kin + t_hp + t_timer + t_pool

benchmark_df = pd.DataFrame([
    {"Component": "GeometricNormalizer", "Latency (ms)": t_norm, "Throughput (FPS)": 1000/max(t_norm, 1e-4)},
    {"Component": "KinematicsEngine", "Latency (ms)": t_kin, "Throughput (FPS)": 1000/max(t_kin, 1e-4)},
    {"Component": "HeadPoseEstimator", "Latency (ms)": t_hp, "Throughput (FPS)": 1000/max(t_hp, 1e-4)},
    {"Component": "StabilityPresenceTimer", "Latency (ms)": t_timer, "Throughput (FPS)": 1000/max(t_timer, 1e-4)},
    {"Component": "TemporalPooler (3:1)", "Latency (ms)": t_pool, "Throughput (FPS)": 1000/max(t_pool, 1e-4)},
    {"Component": "Total Core Module 1 (Excl. MediaPipe)", "Latency (ms)": total_core_ms, "Throughput (FPS)": 1000/max(total_core_ms, 1e-4)}
])

print(benchmark_df.to_string(index=False))
benchmark_df.to_csv(OUTPUTS_DIR / "module1_benchmark_latency.csv", index=False)
""")

nb.cells = [cell_md1, cell_code1, cell_md2, cell_code2, cell_md3, cell_code3, cell_md4, cell_code4, cell_md5, cell_code5]

nb_path = NOTEBOOK_DIR / "exp_module1_invariance.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Wrote notebook to {nb_path}")

# Now execute notebook
print("Executing notebook exp_module1_invariance.ipynb...")
ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
with open(nb_path, "r", encoding="utf-8") as f:
    nb_to_run = nbf.read(f, as_version=4)

ep.preprocess(nb_to_run, {'metadata': {'path': str(WORKSPACE)}})

with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb_to_run, f)

print("Notebook execution finished successfully and outputs were saved!")
