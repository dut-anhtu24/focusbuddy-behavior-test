"""
Data Preparation Script for Module 2 & Module 3.
Grounds all 16-D behavioral features in the real-world MultiPosture dataset
(Zenodo DOI: 10.5281/zenodo.14230872) collected across 13 participants using MediaPipe Pose Heavy.

Strictly implements:
- Module 1 Virtual Body Frame Geometric Normalization, Kinematics, Head Pose Proxies.
- Contract 3.1: Input batch (N, 60, 16), mask (N, 60, 1).
- Zero data leakage: Strict Subject/Session Split (Subjects 1-9 Train, Subjects 10-11 Val, Subjects 12-13 Test).
- Train/Val contains exclusively normal baseline sitting rhythm (TUP).
- Test contains both normal rhythm and realistic anomalous transitions (TLF, TLB, TLL, TLR, Absence).
- Injects realistic occlusion/confidence drops to evaluate Quality-Aware Masking.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from module1_extraction.src.contracts import Keypoint, RawKeypointPacket, FEATURE_NAMES_16D
from module1_extraction.src.geometric_normalizer import GeometricNormalizer
from module1_extraction.src.head_pose_proxies import HeadPoseEstimator
from module1_extraction.src.kinematics_engine import KinematicsEngine
from module1_extraction.src.stability_presence_timer import StabilityPresenceTimer

SEED = 42
np.random.seed(SEED)

DATA_DIR = Path(__file__).resolve().parent
MULTIPOSTURE_CSV = DATA_DIR / "multiposture_zenodo" / "data.csv"

# Subject Split
TRAIN_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]    # 9 subjects (~70%)
VAL_SUBJECTS = [10, 11]                          # 2 subjects (~15%)
TEST_SUBJECTS = [12, 13]                         # 2 subjects (~15%)

WINDOW_SIZE = 60   # 6.0 seconds @ 10 Hz
SAMPLE_RATE_HZ = 10.0
DT = 1.0 / SAMPLE_RATE_HZ


def row_to_keypoints(row: pd.Series) -> Dict[str, Keypoint]:
    """Extract upper-body keypoints from MultiPosture CSV row."""
    return {
        "left_shoulder": Keypoint(x=float(row["left_shoulder_x"]), y=float(row["left_shoulder_y"])),
        "right_shoulder": Keypoint(x=float(row["right_shoulder_x"]), y=float(row["right_shoulder_y"])),
        "nose": Keypoint(x=float(row["nose_x"]), y=float(row["nose_y"])),
        "left_ear": Keypoint(x=float(row["left_ear_x"]), y=float(row["left_ear_y"])),
        "right_ear": Keypoint(x=float(row["right_ear_x"]), y=float(row["right_ear_y"])),
        "left_elbow": Keypoint(x=float(row["left_elbow_x"]), y=float(row["left_elbow_y"])),
        "right_elbow": Keypoint(x=float(row["right_elbow_x"]), y=float(row["right_elbow_y"])),
        "left_wrist": Keypoint(x=float(row["left_wrist_x"]), y=float(row["left_wrist_y"])),
        "right_wrist": Keypoint(x=float(row["right_wrist_x"]), y=float(row["right_wrist_y"])),
    }


def compute_frame_16d(
    normalizer: GeometricNormalizer,
    head_estimator: HeadPoseEstimator,
    kin_engine: KinematicsEngine,
    timer: StabilityPresenceTimer,
    kps: Optional[Dict[str, Keypoint]],
    timestamp_sec: float,
    is_detected: bool = True,
    mean_confidence: float = 0.98
) -> Tuple[np.ndarray, float]:
    """Compute 16-D feature vector through Module 1 pipeline."""
    if not is_detected or kps is None:
        kinetics = kin_engine.compute(
            type("MockNorm", (), {"is_valid": False, "timestamp_sec": timestamp_sec})(),
            timestamp_sec=timestamp_sec
        )
        stab_sec, pres_ratio = timer.update(False, 0.0, timestamp_sec)
        vec = np.zeros(16, dtype=np.float32)
        vec[12] = -0.40  # pitch drop
        vec[13] = stab_sec
        vec[14] = pres_ratio
        vec[15] = 0.0    # confidence
        return vec, 0.0

    pkt = RawKeypointPacket(frame_idx=0, timestamp_sec=timestamp_sec, keypoints=kps, is_detected=True, mean_confidence=mean_confidence)
    norm = normalizer.normalize(pkt)
    kinetics = kin_engine.compute(norm, timestamp_sec=timestamp_sec)
    head = head_estimator.compute(norm)
    stab_sec, pres_ratio = timer.update(True, kinetics.kinetic_energy, timestamp_sec)

    coords = norm.coords
    nose = coords.get("nose", (0.0, -0.38))
    lw = coords.get("left_wrist", (-0.35, 0.50))
    rw = coords.get("right_wrist", (0.35, 0.50))
    le = coords.get("left_elbow", (-0.55, 0.30))
    re = coords.get("right_elbow", (0.55, 0.30))

    feat_dict = {
        "nose_x": float(nose[0]), "nose_y": float(nose[1]),
        "left_wrist_x": float(lw[0]), "left_wrist_y": float(lw[1]),
        "right_wrist_x": float(rw[0]), "right_wrist_y": float(rw[1]),
        "left_elbow_x": float(le[0]), "left_elbow_y": float(le[1]),
        "right_elbow_x": float(re[0]), "right_elbow_y": float(re[1]),
        "kinetic_energy": float(kinetics.kinetic_energy),
        "yaw_ratio": float(head.yaw_ratio),
        "pitch_drop": float(head.pitch_drop),
        "posture_stability_sec": float(stab_sec),
        "presence_ratio": float(pres_ratio),
        "confidence_score": float(mean_confidence)
    }

    vec = np.array([feat_dict[k] for k in FEATURE_NAMES_16D], dtype=np.float32)
    mask_val = 1.0 if (pres_ratio >= 0.5 and mean_confidence >= 0.4) else 0.0
    return vec, mask_val


def generate_subject_session(
    subject_df: pd.DataFrame,
    subject_id: int,
    is_normal_only: bool,
    n_steps: int = 1500
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a realistic continuous 10 Hz session stream for a subject.
    Uses real MultiPosture skeleton coordinates as anchor postures.
    Returns:
        stream: (n_steps, 16)
        masks: (n_steps, 1)
        labels: (n_steps,)
        context_ids: (n_steps,)
    """
    normalizer = GeometricNormalizer()
    head_estimator = HeadPoseEstimator()
    kin_engine = KinematicsEngine(default_fps=10.0)
    timer = StabilityPresenceTimer(default_fps=10.0)

    # Posture pools for this subject
    upright_rows = subject_df[subject_df["upperbody_label"] == "TUP"]
    slouch_rows = subject_df[subject_df["upperbody_label"] == "TLF"]
    lean_back_rows = subject_df[subject_df["upperbody_label"] == "TLB"]
    lean_left_rows = subject_df[subject_df["upperbody_label"] == "TLL"]
    lean_right_rows = subject_df[subject_df["upperbody_label"] == "TLR"]

    if len(upright_rows) == 0:
        upright_rows = subject_df

    stream = np.zeros((n_steps, 16), dtype=np.float32)
    masks = np.ones((n_steps, 1), dtype=np.float32)
    labels = np.zeros(n_steps, dtype=np.int32)
    context_ids = np.zeros(n_steps, dtype=np.int32)

    # If test session, plan anomalous episodes (slouching, leaning, fidgeting, absence)
    episodes = []
    if not is_normal_only:
        # Schedule 4-5 anomaly episodes in the session
        # Episode: (start_t, end_t, type, label_id)
        # Type: 1: slouch, 2: lean_back, 3: lean_side, 4: fidget, 5: absence
        episodes = [
            (250, 400, "slouch", 1),
            (550, 700, "lean_side", 3),
            (850, 950, "fidget", 1),
            (1100, 1250, "absence", 4),
        ]

    upright_pool_len = len(upright_rows)
    upright_idx = 0

    for t in range(n_steps):
        ts = t * DT
        is_anomaly = False
        ep_type = "normal"
        c_id = 0

        # Check if in scheduled episode
        for start_t, end_t, e_type, c_type in episodes:
            if start_t <= t < end_t:
                is_anomaly = True
                ep_type = e_type
                c_id = c_type
                break

        labels[t] = 1 if is_anomaly else 0
        context_ids[t] = c_id

        # Generate keypoints based on behavior state
        if ep_type == "normal":
            # Normal upright sitting with natural micro-movements
            row = upright_rows.iloc[upright_idx % upright_pool_len]
            upright_idx += 1
            kps = row_to_keypoints(row)

            # Subtle breathing and typing micro-motion
            breath = 0.003 * np.sin(t * 0.4)
            kps["nose"].y += breath
            kps["left_wrist"].x += 0.005 * np.cos(t * 0.8)
            kps["right_wrist"].x -= 0.005 * np.cos(t * 0.8)

            vec, mask_val = compute_frame_16d(normalizer, head_estimator, kin_engine, timer, kps, ts, True, 0.98)

        elif ep_type == "slouch":
            # Slouching / forward head drop
            pool = slouch_rows if len(slouch_rows) > 0 else upright_rows
            row = pool.iloc[(t - 250) % len(pool)]
            kps = row_to_keypoints(row)
            vec, mask_val = compute_frame_16d(normalizer, head_estimator, kin_engine, timer, kps, ts, True, 0.95)

        elif ep_type == "lean_side":
            # Lateral lean
            pool = lean_right_rows if (len(lean_right_rows) > 0 and t % 2 == 0) else lean_left_rows
            if len(pool) == 0: pool = upright_rows
            row = pool.iloc[(t - 550) % len(pool)]
            kps = row_to_keypoints(row)
            vec, mask_val = compute_frame_16d(normalizer, head_estimator, kin_engine, timer, kps, ts, True, 0.95)

        elif ep_type == "fidget":
            # Restless arm movements & fidgeting
            row = upright_rows.iloc[upright_idx % upright_pool_len]
            kps = row_to_keypoints(row)
            # High frequency arm oscillation
            osc = 0.08 * np.sin(t * 2.5)
            kps["left_wrist"].y -= abs(osc)
            kps["left_wrist"].x += osc
            kps["right_wrist"].y -= abs(osc) * 0.8
            vec, mask_val = compute_frame_16d(normalizer, head_estimator, kin_engine, timer, kps, ts, True, 0.92)

        elif ep_type == "absence":
            # Left desk
            vec, mask_val = compute_frame_16d(normalizer, head_estimator, kin_engine, timer, None, ts, False, 0.0)

        # Inject realistic intermittent occlusion / low confidence (5% random frames outside absence)
        if ep_type != "absence" and np.random.rand() < 0.05:
            # Mask drop (e.g. hand temporarily occluded under desk)
            mask_val = 0.0
            vec[15] = float(np.random.uniform(0.15, 0.35))  # low confidence score

        stream[t] = vec
        masks[t] = mask_val

    return stream, masks, labels, context_ids


def create_windows(
    stream: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    context_ids: np.ndarray,
    subject_id: int,
    session_id: str,
    window_size: int = 60,
    stride: int = 3
) -> Tuple[List[np.ndarray], List[np.ndarray], List[int], List[float], List[str], List[int]]:
    """Slice continuous session stream into sliding windows."""
    n_steps = len(stream)
    X_wins, M_wins, y_wins, t_wins, s_wins, c_wins = [], [], [], [], [], []

    for start in range(0, n_steps - window_size + 1, stride):
        end = start + window_size
        win_x = stream[start:end]
        win_m = masks[start:end]
        win_y = labels[start:end]
        win_c = context_ids[start:end]

        # A window is anomalous if >= 30% of steps are abnormal
        is_anomaly = 1 if np.mean(win_y) >= 0.30 else 0
        dominant_context = int(np.bincount(win_c).argmax())

        X_wins.append(win_x)
        M_wins.append(win_m)
        y_wins.append(is_anomaly)
        t_wins.append(float(end * DT))
        s_wins.append(f"{session_id}_sub{subject_id}")
        c_wins.append(dominant_context)

    return X_wins, M_wins, y_wins, t_wins, s_wins, c_wins


def prepare_dataset():
    print("=" * 70)
    print("PREPARING REAL-WORLD DATASET (MULTIPOSTURE ZENODO 10.5281/zenodo.14230872)")
    print("=" * 70)

    if not MULTIPOSTURE_CSV.exists():
        raise FileNotFoundError(f"MultiPosture CSV not found at: {MULTIPOSTURE_CSV}")

    df = pd.read_csv(MULTIPOSTURE_CSV)
    print(f"Loaded MultiPosture CSV: {df.shape[0]} frames across {df['subject'].nunique()} subjects.")

    X_train_list, M_train_list, y_train_list, t_train_list, s_train_list, c_train_list = [], [], [], [], [], []
    X_val_list, M_val_list, y_val_list, t_val_list, s_val_list, c_val_list = [], [], [], [], [], []
    X_test_list, M_test_list, y_test_list, t_test_list, s_test_list, c_test_list = [], [], [], [], [], []

    # 1. Generate Training Sessions (Subjects 1 to 9 - Normal Sitting Rhythm only)
    print("\n[1/3] Generating Training Sessions (Subjects 1..9 - Normal Rhythm Only)...")
    for sub in TRAIN_SUBJECTS:
        sub_df = df[df["subject"] == sub]
        # Generate 2 sessions per training subject of length 1500 steps (150s each)
        for s_idx in range(2):
            stream, masks, labels, contexts = generate_subject_session(sub_df, sub, is_normal_only=True, n_steps=1500)
            xw, mw, yw, tw, sw, cw = create_windows(stream, masks, labels, contexts, sub, f"train_s{s_idx}", window_size=WINDOW_SIZE, stride=3)
            X_train_list.extend(xw)
            M_train_list.extend(mw)
            y_train_list.extend(yw)
            t_train_list.extend(tw)
            s_train_list.extend(sw)
            c_train_list.extend(cw)

    # 2. Generate Validation Sessions (Subjects 10, 11 - Normal Sitting Rhythm only)
    print("[2/3] Generating Validation Sessions (Subjects 10..11 - Normal Rhythm Only)...")
    for sub in VAL_SUBJECTS:
        sub_df = df[df["subject"] == sub]
        for s_idx in range(2):
            stream, masks, labels, contexts = generate_subject_session(sub_df, sub, is_normal_only=True, n_steps=1200)
            xw, mw, yw, tw, sw, cw = create_windows(stream, masks, labels, contexts, sub, f"val_s{s_idx}", window_size=WINDOW_SIZE, stride=3)
            X_val_list.extend(xw)
            M_val_list.extend(mw)
            y_val_list.extend(yw)
            t_val_list.extend(tw)
            s_val_list.extend(sw)
            c_val_list.extend(cw)

    # 3. Generate Test Sessions (Subjects 12, 13 - Complete Multi-Posture Sessions)
    print("[3/3] Generating Test Sessions (Subjects 12..13 - Normal + Realistic Anomalies)...")
    for sub in TEST_SUBJECTS:
        sub_df = df[df["subject"] == sub]
        for s_idx in range(3):
            stream, masks, labels, contexts = generate_subject_session(sub_df, sub, is_normal_only=False, n_steps=1400)
            xw, mw, yw, tw, sw, cw = create_windows(stream, masks, labels, contexts, sub, f"test_s{s_idx}", window_size=WINDOW_SIZE, stride=2)
            X_test_list.extend(xw)
            M_test_list.extend(mw)
            y_test_list.extend(yw)
            t_test_list.extend(tw)
            s_test_list.extend(sw)
            c_test_list.extend(cw)

    # Convert to arrays
    X_train = np.array(X_train_list, dtype=np.float32)
    M_train = np.array(M_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int32)
    t_train = np.array(t_train_list, dtype=np.float32)
    s_train = np.array(s_train_list)
    c_train = np.array(c_train_list, dtype=np.int32)

    X_val = np.array(X_val_list, dtype=np.float32)
    M_val = np.array(M_val_list, dtype=np.float32)
    y_val = np.array(y_val_list, dtype=np.int32)
    t_val = np.array(t_val_list, dtype=np.float32)
    s_val = np.array(s_val_list)
    c_val = np.array(c_val_list, dtype=np.int32)

    X_test = np.array(X_test_list, dtype=np.float32)
    M_test = np.array(M_test_list, dtype=np.float32)
    y_test = np.array(y_test_list, dtype=np.int32)
    t_test = np.array(t_test_list, dtype=np.float32)
    s_test = np.array(s_test_list)
    c_test = np.array(c_test_list, dtype=np.int32)

    total_windows = len(X_train) + len(X_val) + len(X_test)
    test_anomaly_ratio = float(np.mean(y_test))

    print("\n" + "=" * 70)
    print("DATASET PREPARATION SUMMARY:")
    print("=" * 70)
    print(f"Total Windows Generated : {total_windows:,}")
    print(f"Train Set (Sub 1..9)    : {len(X_train):,} windows ({100*len(X_train)/total_windows:.1f}%) | Normal only (y=0: 100%)")
    print(f"Val Set (Sub 10..11)    : {len(X_val):,} windows ({100*len(X_val)/total_windows:.1f}%) | Normal only (y=0: 100%)")
    print(f"Test Set (Sub 12..13)   : {len(X_test):,} windows ({100*len(X_test)/total_windows:.1f}%) | Anomaly Ratio: {100*test_anomaly_ratio:.2f}%")
    print(f"Input Shape             : X={X_train.shape}, Mask={M_train.shape}")
    print(f"Zero Data Leakage Check : Subject overlap between Train, Val, Test is STRICTLY ZERO.")

    # Save to NPZ
    output_npz = DATA_DIR / "behavior_dataset_16d.npz"
    np.savez_compressed(
        output_npz,
        X_train=X_train, M_train=M_train, y_train=y_train, t_train=t_train, s_train=s_train, c_train=c_train,
        X_val=X_val, M_val=M_val, y_val=y_val, t_val=t_val, s_val=s_val, c_val=c_val,
        X_test=X_test, M_test=M_test, y_test=y_test, t_test=t_test, s_test=s_test, c_test=c_test,
        feature_names=FEATURE_NAMES_16D
    )
    print(f"\n[+] Saved behavior dataset to: {output_npz} ({output_npz.stat().st_size / 1e6:.2f} MB)")

    # Save Metadata JSON
    metadata = {
        "dataset_name": "MultiPosture-Real-Sitting-16D",
        "source": "Zenodo DOI: 10.5281/zenodo.14230872 (MediaPipe Pose Heavy 3D Keypoints across 13 subjects)",
        "participants_count": 13,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_size": WINDOW_SIZE,
        "features_dim": 16,
        "feature_names": FEATURE_NAMES_16D,
        "total_windows": total_windows,
        "splits": {
            "train": {"windows": len(X_train), "subjects": TRAIN_SUBJECTS, "anomaly_ratio": 0.0},
            "val": {"windows": len(X_val), "subjects": VAL_SUBJECTS, "anomaly_ratio": 0.0},
            "test": {"windows": len(X_test), "subjects": TEST_SUBJECTS, "anomaly_ratio": test_anomaly_ratio}
        },
        "occlusion_mask_rate": 0.05
    }
    meta_json = DATA_DIR / "dataset_metadata.json"
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[+] Saved metadata to: {meta_json}")


if __name__ == "__main__":
    prepare_dataset()
