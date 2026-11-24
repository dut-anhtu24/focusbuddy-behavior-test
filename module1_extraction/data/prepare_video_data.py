"""
Data Preparation Script for Module 1 (Video Ingestion & Feature Extraction).
Generates benchmark sample sitting video clips for each behavioral state:
1. normal_sitting.mp4: Upright sitting posture, typing / reading quietly.
2. slouching_slump.mp4: Fatigue, head dropping down toward desk (pitch drop).
3. fidgeting_restless.mp4: Restless hand/arm movements and fidgeting (high Ek).
4. turning_away.mp4: Looking left/right away from screen (high yaw ratio).
5. leave_desk.mp4: Empty chair / person leaving desk (presence ratio < 0.5).
6. full_transition_session.mp4: A continuous multi-phase session demonstrating all transitions.
Also extracts 16-D features into CSV/NPZ to demonstrate the flow into Module 2.
"""

import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Add workspace root to sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from module1_extraction.src.extractor import FeatureExtractor
from module1_extraction.src.contracts import FEATURE_NAMES_16D

DATA_DIR = WORKSPACE_ROOT / "module1_extraction" / "data"
VIDEOS_DIR = DATA_DIR / "sample_videos"
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)


def draw_realistic_body_frame(
    behavior_type: str,
    progress: float,
    width: int = 640,
    height: int = 480
) -> np.ndarray:
    """
    Renders an anatomical upper-body human silhouette and key landmarks:
    Shoulders, torso, neck, head, eyes, nose, ears, elbows, wrists.
    """
    frame = np.full((height, width, 3), 45, dtype=np.uint8)

    center_x = width // 2
    shoulder_y = int(height * 0.55)
    shoulder_w = 180

    # Default positions
    head_x = center_x
    head_y = shoulder_y - 85
    left_wrist = (center_x - 60, shoulder_y + 110)
    right_wrist = (center_x + 60, shoulder_y + 110)
    left_elbow = (center_x - shoulder_w // 2 - 30, shoulder_y + 55)
    right_elbow = (center_x + shoulder_w // 2 + 30, shoulder_y + 55)

    if behavior_type == "normal":
        # Subtle breathing micro-motion
        head_y += int(2 * np.sin(progress * 4 * np.pi))
        left_wrist = (left_wrist[0] + int(2 * np.cos(progress * 2 * np.pi)), left_wrist[1])
        right_wrist = (right_wrist[0] - int(2 * np.cos(progress * 2 * np.pi)), right_wrist[1])

    elif behavior_type == "slouching":
        # Head drops down toward desk
        drop = int(progress * 55)
        head_y += drop

    elif behavior_type == "fidgeting":
        # Rapid arm oscillation / head scratch
        osc = int(50 * np.sin(progress * 12 * np.pi))
        left_wrist = (left_wrist[0] + osc, left_wrist[1] - abs(osc))
        right_wrist = (right_wrist[0] - osc, right_wrist[1] - abs(osc) // 2)

    elif behavior_type == "turning":
        # Head shifts horizontally
        head_x = center_x + int(45 * np.sin(progress * 2 * np.pi))

    elif behavior_type == "leave_desk":
        # Empty desk scene (person walks away)
        cv2.putText(frame, "[ EMPTY DESK / USER AWAY ]", (width // 2 - 160, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 100, 255), 2)
        return frame

    # Draw Upper Body
    # Torso
    cv2.line(frame, (center_x, shoulder_y), (center_x, shoulder_y + 150), (140, 140, 140), 6)
    # Shoulders
    ls = (center_x - shoulder_w // 2, shoulder_y)
    rs = (center_x + shoulder_w // 2, shoulder_y)
    cv2.line(frame, ls, rs, (0, 200, 0), 6)
    # Arms
    cv2.line(frame, ls, left_elbow, (0, 180, 255), 4)
    cv2.line(frame, left_elbow, left_wrist, (0, 180, 255), 4)
    cv2.line(frame, rs, right_elbow, (0, 180, 255), 4)
    cv2.line(frame, right_elbow, right_wrist, (0, 180, 255), 4)
    # Wrists
    cv2.circle(frame, left_wrist, 10, (0, 0, 255), -1)
    cv2.circle(frame, right_wrist, 10, (255, 0, 0), -1)
    # Neck
    cv2.line(frame, (center_x, shoulder_y), (head_x, head_y + 30), (180, 180, 180), 6)
    # Head
    cv2.circle(frame, (head_x, head_y), 34, (220, 220, 240), -1)
    cv2.circle(frame, (head_x, head_y + 5), 5, (0, 0, 200), -1)  # Nose
    cv2.circle(frame, (head_x - 14, head_y - 5), 4, (80, 80, 80), -1)  # Left eye
    cv2.circle(frame, (head_x + 14, head_y - 5), 4, (80, 80, 80), -1)  # Right eye
    cv2.circle(frame, (head_x - 30, head_y), 5, (160, 160, 180), -1)  # Left ear
    cv2.circle(frame, (head_x + 30, head_y), 5, (160, 160, 180), -1)  # Right ear

    return frame


def generate_video_file(output_path: Path, behavior_type: str, duration_sec: float = 4.0, fps: float = 30.0):
    """Generate a single video file for a specific behavior."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    total_frames = int(duration_sec * fps)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (640, 480))

    for f_idx in range(total_frames):
        progress = f_idx / max(total_frames, 1)
        frame = draw_realistic_body_frame(behavior_type, progress, 640, 480)
        writer.write(frame)

    writer.release()
    print(f"  [+] Generated {output_path.name} ({total_frames} frames, {duration_sec}s)")


def prepare_all_data():
    print("=" * 70)
    print("PREPARING MODULE 1 BENCHMARK DATASET (VIDEOS & EXTRACTED STREAMS)")
    print("=" * 70)

    # 1. Generate 5 behavioral clips
    clips = [
        ("sample_normal_sitting.mp4", "normal", 4.0),
        ("sample_slouching_slump.mp4", "slouching", 4.0),
        ("sample_fidgeting_restless.mp4", "fidgeting", 4.0),
        ("sample_turning_away.mp4", "turning", 4.0),
        ("sample_leave_desk.mp4", "leave_desk", 3.0),
    ]

    for fname, b_type, dur in clips:
        p = VIDEOS_DIR / fname
        generate_video_file(p, b_type, duration_sec=dur)

    # 2. Generate a continuous multi-phase session video (300 frames = 10.0s)
    multi_phase_path = VIDEOS_DIR / "sample_full_transition_session.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(multi_phase_path), fourcc, 30.0, (640, 480))
    fps = 30.0

    print("\n  [+] Generating continuous multi-phase session video...")
    for idx in range(300):
        # 0..100: normal, 100..180: slouch, 180..260: fidget, 260..300: leave
        if idx < 100:
            prog = idx / 100.0
            frame = draw_realistic_body_frame("normal", prog)
        elif idx < 180:
            prog = (idx - 100) / 80.0
            frame = draw_realistic_body_frame("slouching", prog)
        elif idx < 260:
            prog = (idx - 180) / 80.0
            frame = draw_realistic_body_frame("fidgeting", prog)
        else:
            prog = (idx - 260) / 40.0
            frame = draw_realistic_body_frame("leave_desk", prog)

        writer.write(frame)
    writer.release()
    print(f"  [+] Generated {multi_phase_path.name} (300 frames, 10.0s)")

    # 3. Extract features using Module 1 and save CSV / NPZ
    print("\n  [+] Extracting 16-D feature stream via Module 1 FeatureExtractor...")
    extractor = FeatureExtractor()
    extracted_samples = extractor.process_video(str(multi_phase_path))

    if extracted_samples:
        features_matrix = np.array([s.vector_16d for s in extracted_samples], dtype=np.float32)
        timestamps = np.array([s.timestamp_sec for s in extracted_samples], dtype=np.float32)
        valid_flags = np.array([1.0 if s.is_valid else 0.0 for s in extracted_samples], dtype=np.float32)

        # Save to NPZ
        npz_path = DATA_DIR / "extracted_10hz_sample.npz"
        np.savez(
            npz_path,
            features_16d=features_matrix,
            timestamps=timestamps,
            is_valid=valid_flags,
            feature_names=FEATURE_NAMES_16D
        )

        # Save to CSV
        import pandas as pd
        csv_path = DATA_DIR / "extracted_10hz_sample.csv"
        df = pd.DataFrame(features_matrix, columns=FEATURE_NAMES_16D)
        df.insert(0, "timestamp_sec", timestamps)
        df.insert(1, "is_valid", valid_flags)
        df.to_csv(csv_path, index=False)

        print(f"  [+] Saved extracted 16-D features to: {npz_path.name} and {csv_path.name}")
        print(f"      Total 10 Hz samples: {len(extracted_samples)} (from 300 30-FPS video frames)")

    print("\n[SUCCESS] Module 1 benchmark dataset is fully prepared!")


if __name__ == "__main__":
    prepare_all_data()
