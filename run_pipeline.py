"""
CLI Entry Point: Run FocusBuddy End-to-End Pipeline.
Usage:
    # Run synthetic demonstration (3 phases: Upright -> Slump -> Fidgeting)
    python run_pipeline.py --source synthetic --frames 300 --output-video outputs/pipeline_run.mp4

    # Run on existing video file
    python run_pipeline.py --source video --video-path path/to/input.mp4

    # Run on live webcam stream
    python run_pipeline.py --source webcam --camera-id 0
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from pipeline.focus_buddy_pipeline import FocusBuddyPipeline


def generate_synthetic_frame(frame_idx: int, width: int = 640, height: int = 480) -> np.ndarray:
    """
    Synthesize an animated frame representing sitting human behavior across 3 distinct phases:
    - Phase 1 (0..120 frames): Upright, quiet sitting (Normal rhythm)
    - Phase 2 (120..220 frames): Slouching / Head dropping towards desk
    - Phase 3 (220..320 frames): Restless arm fidgeting / shaking
    """
    frame = np.full((height, width, 3), 35, dtype=np.uint8)

    center_x = width // 2
    shoulder_y = int(height * 0.58)
    shoulder_w = 170

    # Normal sitting anchors
    if frame_idx < 120:
        # Phase 1: Focused upright
        head_y = shoulder_y - 85
        head_x = center_x
        lw = (center_x - 55, shoulder_y + 115)
        rw = (center_x + 55, shoulder_y + 115)
        phase_label = "Phase 1: Focused Upright Sitting (Normal Rhythm)"

    elif frame_idx < 220:
        # Phase 2: Slouching / head dropping
        progress = min((frame_idx - 120) / 40.0, 1.0)
        head_y = int(shoulder_y - 85 + progress * 55)  # Drop head down close to shoulders/desk
        head_x = center_x + int(10 * np.sin(frame_idx * 0.1))
        lw = (center_x - 55, shoulder_y + 115)
        rw = (center_x + 55, shoulder_y + 115)
        phase_label = "Phase 2: Slouching / Head Drop Anomaly"

    else:
        # Phase 3: Fidgeting & arm movement
        head_y = shoulder_y - 75
        head_x = center_x
        osc = int(45 * np.sin(frame_idx * 0.6))
        lw = (center_x - 55 + osc, shoulder_y + 90 - abs(osc))
        rw = (center_x + 55 - osc, shoulder_y + 90 + abs(osc))
        phase_label = "Phase 3: Fidgeting & Restless Arm Oscillation"

    # Draw stick figure body
    ls = (center_x - shoulder_w // 2, shoulder_y)
    rs = (center_x + shoulder_w // 2, shoulder_y)
    le = (center_x - shoulder_w // 2 - 35, shoulder_y + 60)
    re = (center_x + shoulder_w // 2 + 35, shoulder_y + 60)

    # Torso line
    cv2.line(frame, (center_x, shoulder_y), (center_x, shoulder_y + 140), (120, 120, 120), 4)
    # Shoulders
    cv2.line(frame, ls, rs, (0, 220, 0), 5)
    # Arms
    cv2.line(frame, ls, le, (0, 180, 255), 3)
    cv2.line(frame, le, lw, (0, 180, 255), 3)
    cv2.line(frame, rs, re, (0, 180, 255), 3)
    cv2.line(frame, re, rw, (0, 180, 255), 3)
    # Hands
    cv2.circle(frame, lw, 9, (0, 0, 255), -1)
    cv2.circle(frame, rw, 9, (255, 0, 0), -1)
    # Head & Face
    cv2.circle(frame, (head_x, head_y), 32, (220, 220, 240), -1)
    cv2.circle(frame, (head_x, head_y + 5), 4, (0, 0, 200), -1)  # Nose
    cv2.circle(frame, (head_x - 14, head_y - 4), 3, (80, 80, 80), -1)  # Left eye
    cv2.circle(frame, (head_x + 14, head_y - 4), 3, (80, 80, 80), -1)  # Right eye

    # Phase badge at bottom
    cv2.putText(frame, phase_label, (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="FocusBuddy End-to-End Pipeline Runner")
    parser.add_argument("--source", type=str, default="synthetic", choices=["synthetic", "video", "webcam"],
                        help="Input video source")
    parser.add_argument("--video-path", type=str, default=None, help="Path to input video file")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam device ID")
    parser.add_argument("--frames", type=int, default=300, help="Number of frames for synthetic stream")
    parser.add_argument("--model", type=str, default="lstm_ae", choices=["lstm_ae", "transformer_ae", "statistical"],
                        help="Module 2 Baseline model type")
    parser.add_argument("--detector", type=str, default="cusum", choices=["cusum", "ewma"],
                        help="Module 3 Change point detector")
    parser.add_argument("--device", type=str, default=None, help="Device: cuda or cpu")
    parser.add_argument("--output-video", type=str, default="outputs/pipeline_run_output.mp4",
                        help="Path to save output video with HUD")
    parser.add_argument("--output-events", type=str, default="outputs/pipeline_run_events.json",
                        help="Path to save change-point events JSON")
    args = parser.parse_args()

    # Resolve output paths
    out_video_path = WORKSPACE_ROOT / args.output_video
    out_events_path = WORKSPACE_ROOT / args.output_events
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    out_events_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FOCUSBUDDY: END-TO-END PIPELINE (MODULE 1 -> MODULE 2 -> MODULE 3)")
    print(f"Source: {args.source.upper()} | Model: {args.model.upper()} | Detector: {args.detector.upper()}")
    print("=" * 70)

    pipeline = FocusBuddyPipeline(
        model_type=args.model,
        detector_type=args.detector,
        device=args.device,
        window_size=60
    )

    if args.source == "synthetic":
        width, height = 640, 480
        fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

        print(f"Running synthetic stream for {args.frames} frames (~{args.frames/30.0:.1f}s)...")
        t0 = time.time()

        for idx in range(args.frames):
            ts = idx / fps
            frame = generate_synthetic_frame(idx, width, height)
            res = pipeline.process_frame(frame, timestamp_sec=ts, is_bgr=True, render_hud=True)

            if res.hud_frame is not None:
                writer.write(res.hud_frame)

            if (idx + 1) % 60 == 0:
                print(f"  Frame {idx+1}/{args.frames} ({ts:.1f}s) | Status: {res.status}")

        writer.release()
        elapsed = time.time() - t0
        print("-" * 70)
        print(f"Completed in {elapsed:.2f}s ({args.frames / elapsed:.1f} FPS).")
        print(f"Saved HUD video to: {out_video_path}")

        # Save events
        with open(out_events_path, "w", encoding="utf-8") as f:
            json.dump(pipeline.event_history, f, indent=2)
        print(f"Saved {len(pipeline.event_history)} change-point events to: {out_events_path}")

    elif args.source == "video":
        if not args.video_path:
            print("Error: --video-path required when --source is video.")
            sys.exit(1)
        summary = pipeline.process_video(
            video_path=args.video_path,
            output_video_path=str(out_video_path),
            output_events_path=str(out_events_path)
        )
        print(f"Finished processing video: {summary}")

    elif args.source == "webcam":
        cap = cv2.VideoCapture(args.camera_id)
        if not cap.isOpened():
            print(f"Error: Cannot open webcam ID {args.camera_id}")
            sys.exit(1)

        print("Streaming from webcam... Press 'q' to quit.")
        frame_idx = 0
        fps = 30.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            ts = frame_idx / fps
            res = pipeline.process_frame(frame, timestamp_sec=ts, is_bgr=True, render_hud=True)

            if res.hud_frame is not None:
                cv2.imshow("FocusBuddy Real-Time Pipeline", res.hud_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_idx += 1

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
