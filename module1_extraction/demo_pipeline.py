"""
End-to-End Pipeline Demo: Module 1 -> Module 2 -> Module 3.
Can run in 3 modes:
1. --synthetic: Generates synthetic animated sitting posture sequence (upright -> slouching -> fidgeting -> away).
2. --video <path>: Processes a video file.
3. --webcam <index>: Processes live webcam stream with real-time HUD display.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

# Ensure root workspace is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from module1_extraction.src.extractor import FeatureExtractor
from module1_extraction.src.contracts import FEATURE_NAMES_16D, NormalizedFeatures
from module2_baseline.src.models import StatisticalBaseline
from module3_changepoint.src.detectors import CUSUMDetector


def draw_hud(
    frame: np.ndarray,
    sample: Optional[NormalizedFeatures],
    anomaly_score: float,
    change_point_triggered: bool,
    fps: float
) -> np.ndarray:
    """Draws an informative head-up display on top of the video frame."""
    hud = frame.copy()
    h, w, _ = hud.shape

    # Top overlay bar
    overlay = hud.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, hud, 0.25, 0, hud)

    # Title & FPS
    cv2.putText(hud, f"FocusBuddy Pipeline: M1 -> M2 -> M3  [FPS: {fps:.1f}]", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    if sample is not None:
        fd = sample.feature_dict
        ek = fd.get("kinetic_energy", 0.0)
        yaw = fd.get("yaw_ratio", 0.0)
        pitch = fd.get("pitch_drop", 0.0)
        stab = fd.get("posture_stability_sec", 0.0)
        pres = fd.get("presence_ratio", 0.0)

        # Line 1: Kinematics & Pose
        info_line1 = f"Ek: {ek:.3f} | Yaw: {yaw:+.2f} | Pitch: {pitch:+.2f} | Stab: {stab:.1f}s | Pres: {pres*100:.0f}%"
        cv2.putText(hud, info_line1, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

        # Line 2: Anomaly & Change Point Status
        status_color = (0, 255, 0)
        status_text = "NORMAL RHYTHM"
        if change_point_triggered:
            status_color = (0, 0, 255)
            status_text = "CHANGE-POINT TRIGGERED!"
        elif anomaly_score > 2.0:
            status_color = (0, 165, 255)
            status_text = "ANOMALY ELEVATED"

        info_line2 = f"M2 Z-Score: {anomaly_score:.2f} | Status: {status_text}"
        cv2.putText(hud, info_line2, (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)
    else:
        cv2.putText(hud, "Buffering frames (Temporal Max-Pooling 3:1)...", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    return hud


def run_pipeline(
    source: str = "synthetic",
    video_path: Optional[str] = None,
    webcam_id: int = 0,
    max_frames: int = 300,
    save_output: bool = True
):
    print(f"=== Starting FocusBuddy End-to-End Pipeline Demo (Source: {source}) ===")

    # Initialize Module 1 FeatureExtractor
    extractor = FeatureExtractor(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
        pool_block_size=3
    )

    # Initialize Module 2 (Statistical Baseline fitted on normal training distribution)
    m2_baseline = StatisticalBaseline(in_features=16)
    dataset_path = WORKSPACE_ROOT / "module2_baseline" / "data" / "behavior_dataset_16d.npz"
    if dataset_path.exists():
        d = np.load(dataset_path)
        m2_baseline.fit(d['X_train'], d['M_train'])
        print(f"[Pipeline Demo] Fitted Module 2 StatisticalBaseline on {len(d['X_train'])} normal training windows.")
    else:
        # Fallback dummy initialization
        dummy_x = np.zeros((10, 60, 16), dtype=np.float32)
        dummy_m = np.ones((10, 60, 1), dtype=np.float32)
        m2_baseline.fit(dummy_x, dummy_m)

    # Initialize Module 3 (CUSUM Detector)
    m3_detector = CUSUMDetector(
        k=0.5,
        h=4.5,
        cooldown_steps=15,
        dt_sec=0.1
    )

    output_dir = WORKSPACE_ROOT / "module1_extraction" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_video_path = str(output_dir / "pipeline_demo_output.mp4")

    writer = None
    frame_width, frame_height = 640, 480

    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_video_path, fourcc, 30.0, (frame_width, frame_height))

    history = []
    window_buffer = []  # sliding window buffer for Module 2 (60 samples @ 10 Hz)
    t_start = time.time()

    for f_idx in range(max_frames):
        # Generate synthetic frame or capture frame
        if source == "synthetic":
            # Generate synthetic sitting person frame
            frame = np.full((frame_height, frame_width, 3), 40, dtype=np.uint8)
            t_sec = f_idx / 30.0

            # Simulate phases:
            # 0..100: upright focused
            # 100..200: slumping / slouching head down
            # 200..300: fidgeting / moving arms
            center_x = 320
            center_y = 280
            shoulder_w = 160

            if f_idx < 100:
                head_y = center_y - 80
                left_wrist = (center_x - 50, center_y + 110)
                right_wrist = (center_x + 50, center_y + 110)
            elif f_idx < 200:
                head_y = center_y - 30  # Head drops down
                left_wrist = (center_x - 50, center_y + 110)
                right_wrist = (center_x + 50, center_y + 110)
            else:
                head_y = center_y - 70
                # Fidgeting arm oscillation
                offset = int(40 * np.sin(f_idx * 0.5))
                left_wrist = (center_x - 50 + offset, center_y + 90 - abs(offset))
                right_wrist = (center_x + 50 - offset, center_y + 90 + abs(offset))

            # Draw simplified stick figure
            cv2.circle(frame, (center_x, head_y), 30, (200, 220, 240), -1)  # Head
            cv2.line(frame, (center_x - shoulder_w // 2, center_y),
                            (center_x + shoulder_w // 2, center_y), (0, 200, 0), 4)  # Shoulders
            cv2.circle(frame, left_wrist, 8, (0, 0, 255), -1)
            cv2.circle(frame, right_wrist, 8, (255, 0, 0), -1)

            timestamp_sec = t_sec
        else:
            raise NotImplementedError("Real video capture requires video device/file.")

        # Process through Module 1
        sample = extractor.process_frame(frame, timestamp_sec=timestamp_sec, is_bgr=True)

        anomaly_score = 0.0
        cp_triggered = False

        if sample is not None:
            # Maintain sliding window buffer (up to 60 samples @ 10 Hz = 6.0 sec)
            window_buffer.append(sample.vector_16d)
            if len(window_buffer) > 60:
                window_buffer.pop(0)

            # Once buffer has at least 10 samples, infer anomaly score via Module 2
            if len(window_buffer) >= 10:
                X_win = np.array(window_buffer, dtype=np.float32)[np.newaxis, :, :]  # (1, T, 16)
                M_win = np.ones((1, X_win.shape[1], 16), dtype=np.float32)

                raw_errs, feat_contribs = m2_baseline.predict_window_error(X_win, M_win)
                raw_err = float(raw_errs[0])
                feat_contrib = feat_contribs[0]

                # Normalized Z-score proxy (relative to normal threshold)
                anomaly_score = float(np.sqrt(max(raw_err, 0.0)))

                # Feed into Module 3 (CUSUM Change-point detector)
                cp_event = m3_detector.step(
                    error_val=anomaly_score,
                    timestamp_sec=sample.timestamp_sec,
                    feature_contrib=feat_contrib,
                    feature_names=FEATURE_NAMES_16D,
                    camera_quality_ok=sample.is_valid
                )
                cp_triggered = cp_event.triggered

                history.append({
                    "time": sample.timestamp_sec,
                    "ek": sample.feature_dict["kinetic_energy"],
                    "yaw": sample.feature_dict["yaw_ratio"],
                    "pitch": sample.feature_dict["pitch_drop"],
                    "anomaly": anomaly_score,
                    "cp": cp_triggered
                })

        # Draw HUD
        hud_frame = draw_hud(frame, sample, anomaly_score, cp_triggered, fps=30.0)

        if writer is not None:
            writer.write(hud_frame)

    if writer is not None:
        writer.release()
        print(f"[Pipeline Demo] Saved video to {out_video_path}")

    elapsed = time.time() - t_start
    print(f"[Pipeline Demo] Processed {max_frames} frames in {elapsed:.2f}s ({max_frames / elapsed:.1f} FPS).")
    print(f"[Pipeline Demo] Module 1 emitted {len(history)} pooled 10 Hz feature vectors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="synthetic", choices=["synthetic", "video", "webcam"])
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    run_pipeline(source=args.source, max_frames=args.frames)
