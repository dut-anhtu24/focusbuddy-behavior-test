"""
Unified Feature Extraction Facade for Module 1.
Integrates:
- PoseTracker (MediaPipe Pose 30 FPS)
- GeometricNormalizer (Virtual Body Frame, shoulder-scale & center invariant)
- KinematicsEngine (Velocities & Extremity Kinetic Energy Ek)
- HeadPoseEstimator (yaw_ratio, pitch_drop)
- StabilityPresenceTimer (posture_stability_sec, presence_ratio)
- TemporalPooler (3:1 Max-Pooling @ Ek argmax -> 10 Hz)
Emits 16-D NormalizedFeatures strictly adhering to Module 1 & Module 2 Contract.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import cv2

from .contracts import (
    FEATURE_NAMES_16D,
    NormalizedFeatures,
    RawKeypointPacket,
    NormalizedKeypoints,
    KinematicsData,
    HeadPoseProxies
)
from .pose_tracker import PoseTracker
from .geometric_normalizer import GeometricNormalizer
from .kinematics_engine import KinematicsEngine
from .head_pose_proxies import HeadPoseEstimator
from .stability_presence_timer import StabilityPresenceTimer
from .temporal_pooler import TemporalPooler


class FeatureExtractor:
    """
    End-to-end pipeline that transforms raw camera frames (30 FPS) into
    invariant 16-D feature vectors @ 10 Hz for Module 2.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
        pool_block_size: int = 3,
        ek_threshold: float = 0.15,
        presence_window_frames: int = 30
    ):
        self.tracker = PoseTracker(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity
        )
        self.normalizer = GeometricNormalizer()
        self.kinematics = KinematicsEngine()
        self.head_pose = HeadPoseEstimator()
        self.timer = StabilityPresenceTimer(
            ek_threshold=ek_threshold,
            window_size_frames=presence_window_frames
        )
        self.pooler = TemporalPooler(block_size=pool_block_size)

        self._frame_counter = 0

    def reset(self) -> None:
        """Reset all internal stateful components."""
        self.tracker.reset()
        self.normalizer.reset()
        self.kinematics.reset()
        self.timer.reset()
        self.pooler.reset()
        self._frame_counter = 0

    def process_frame(
        self,
        frame_rgb_or_bgr: np.ndarray,
        timestamp_sec: Optional[float] = None,
        is_bgr: bool = True
    ) -> Optional[NormalizedFeatures]:
        """
        Process a single 30 FPS video frame.
        Returns a NormalizedFeatures object if a 3:1 pooled sample is ready (10 Hz),
        or None if still buffering within the 3-frame block.
        """
        if timestamp_sec is None:
            timestamp_sec = self._frame_counter * (1.0 / 30.0)
        self._frame_counter += 1

        # 1. Pose Tracking
        raw_packet = self.tracker.process_frame(
            frame_rgb_or_bgr,
            timestamp_sec=timestamp_sec,
            is_bgr=is_bgr
        )

        # 2. Geometric Normalization
        norm_kps = self.normalizer.normalize(raw_packet)

        # 3. Kinematics (Joint velocities & Ek)
        kinetics = self.kinematics.compute(norm_kps)

        # 4. Head Pose Proxies
        head_proxies = self.head_pose.compute(norm_kps)

        # 5. Stability Timer & Presence Ratio
        stability_sec, presence_ratio = self.timer.update(
            is_detected=raw_packet.is_detected,
            kinetic_energy=kinetics.kinetic_energy,
            timestamp_sec=timestamp_sec
        )

        # 6. Build Raw 16-D Feature Vector
        raw_feature = self._build_16d_vector(
            frame_idx=raw_packet.frame_idx,
            timestamp_sec=timestamp_sec,
            norm_kps=norm_kps,
            kinetics=kinetics,
            head_proxies=head_proxies,
            stability_sec=stability_sec,
            presence_ratio=presence_ratio,
            mean_confidence=raw_packet.mean_confidence
        )

        # 7. Temporal Max-Pooling (3:1)
        pooled_sample = self.pooler.push(raw_feature, kinetics.kinetic_energy)
        return pooled_sample

    def flush(self) -> Optional[NormalizedFeatures]:
        """Flush remaining buffered frames at end of stream."""
        return self.pooler.flush()

    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None
    ) -> List[NormalizedFeatures]:
        """
        Process an entire video file from disk and return the list of 10 Hz 16-D samples.
        """
        self.reset()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        results: List[NormalizedFeatures] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret or (max_frames is not None and frame_idx >= max_frames):
                break

            timestamp_sec = frame_idx / fps
            sample = self.process_frame(frame, timestamp_sec=timestamp_sec, is_bgr=True)
            if sample is not None:
                results.append(sample)

            frame_idx += 1

        cap.release()

        # Flush remaining frames if any
        final_sample = self.flush()
        if final_sample is not None:
            results.append(final_sample)

        return results

    def _build_16d_vector(
        self,
        frame_idx: int,
        timestamp_sec: float,
        norm_kps: NormalizedKeypoints,
        kinetics: KinematicsData,
        head_proxies: HeadPoseProxies,
        stability_sec: float,
        presence_ratio: float,
        mean_confidence: float
    ) -> NormalizedFeatures:
        """Pack all computed components into standard 16-D array."""
        coords = norm_kps.coords

        # Extract normalized 2D points (default to (0,0) if missing)
        nose = coords.get("nose", (0.0, -0.40))
        left_wrist = coords.get("left_wrist", (0.0, 0.50))
        right_wrist = coords.get("right_wrist", (0.0, 0.50))
        left_elbow = coords.get("left_elbow", (0.0, 0.30))
        right_elbow = coords.get("right_elbow", (0.0, 0.30))

        feat_dict: Dict[str, float] = {
            "nose_x": float(nose[0]),
            "nose_y": float(nose[1]),
            "left_wrist_x": float(left_wrist[0]),
            "left_wrist_y": float(left_wrist[1]),
            "right_wrist_x": float(right_wrist[0]),
            "right_wrist_y": float(right_wrist[1]),
            "left_elbow_x": float(left_elbow[0]),
            "left_elbow_y": float(left_elbow[1]),
            "right_elbow_x": float(right_elbow[0]),
            "right_elbow_y": float(right_elbow[1]),
            "kinetic_energy": float(kinetics.kinetic_energy),
            "yaw_ratio": float(head_proxies.yaw_ratio),
            "pitch_drop": float(head_proxies.pitch_drop),
            "posture_stability_sec": float(stability_sec),
            "presence_ratio": float(presence_ratio),
            "confidence_score": float(mean_confidence)
        }

        vec = np.array([feat_dict[k] for k in FEATURE_NAMES_16D], dtype=np.float32)

        # Quality flag: presence_ratio >= 0.5 and confidence_score >= 0.4
        is_valid = bool(presence_ratio >= 0.5 and mean_confidence >= 0.4)

        return NormalizedFeatures(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            vector_16d=vec,
            is_valid=is_valid,
            feature_dict=feat_dict
        )
