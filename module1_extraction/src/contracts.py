"""
Data Contracts and Structures for Module 1 (Geometric Invariance & Kinematics)
Strictly conforming to Module 1.pdf Specification.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

# Exact feature ordering matching Module 1 & Module 2 Contract 3.1
FEATURE_NAMES_16D = [
    "nose_x", "nose_y",
    "left_wrist_x", "left_wrist_y", "right_wrist_x", "right_wrist_y",
    "left_elbow_x", "left_elbow_y", "right_elbow_x", "right_elbow_y",
    "kinetic_energy", "yaw_ratio", "pitch_drop",
    "posture_stability_sec", "presence_ratio", "confidence_score"
]


@dataclass
class Keypoint:
    """Represents a 2D/3D anatomic landmark with confidence."""
    x: float
    y: float
    z: float = 0.0
    confidence: float = 1.0
    visible: bool = True


@dataclass
class RawKeypointPacket:
    """Keypoints extracted from a single frame by PoseTracker."""
    frame_idx: int
    timestamp_sec: float
    keypoints: Dict[str, Keypoint] = field(default_factory=dict)
    is_detected: bool = False
    mean_confidence: float = 0.0


@dataclass
class NormalizedKeypoints:
    """Keypoints mapped into Virtual Body Frame (Shoulder Center Origin, Unit Scale)."""
    frame_idx: int
    timestamp_sec: float
    coords: Dict[str, Tuple[float, float]]
    shoulder_center: Tuple[float, float] = (0.0, 0.0)
    shoulder_width: float = 1.0
    raw_shoulder_center: Tuple[float, float] = (0.0, 0.0)
    raw_shoulder_width: float = 1.0
    is_valid: bool = True


@dataclass
class KinematicsData:
    """Joint velocities and extremity kinetic energy."""
    velocities: Dict[str, Tuple[float, float]]
    kinetic_energy: float


@dataclass
class HeadPoseProxies:
    """Geometric head orientation proxies."""
    yaw_ratio: float      # in [-1, 1], looking straight approx 0, turned |yaw| > 0.35
    pitch_drop: float     # in [-0.8, 0.2], upright approx -0.45 to -0.35, slumping > -0.10


@dataclass
class NormalizedFeatures:
    """
    Contract 16-D Feature Output from Module 1.
    Ready for downstream ingestion by Module 2 sliding window buffer.
    """
    frame_idx: int
    timestamp_sec: float
    vector_16d: np.ndarray             # shape (16,), dtype float32
    is_valid: bool                     # True if presence_ratio >= 0.5 and confidence_score >= 0.4
    feature_dict: Dict[str, float] = field(default_factory=dict)
