"""
Module 1: Geometric Invariance, Micro-movement Kinematics & Temporal Max-Pooling.
Outputs 16-D invariant feature vectors @ 10 Hz from 30 FPS video/webcam.
"""

from .contracts import (
    FEATURE_NAMES_16D,
    Keypoint,
    RawKeypointPacket,
    NormalizedKeypoints,
    KinematicsData,
    HeadPoseProxies,
    NormalizedFeatures,
)
from .pose_tracker import PoseTracker
from .geometric_normalizer import GeometricNormalizer
from .kinematics_engine import KinematicsEngine
from .head_pose_proxies import HeadPoseEstimator
from .stability_presence_timer import StabilityPresenceTimer
from .temporal_pooler import TemporalPooler
from .extractor import FeatureExtractor

__all__ = [
    "FEATURE_NAMES_16D",
    "Keypoint",
    "RawKeypointPacket",
    "NormalizedKeypoints",
    "KinematicsData",
    "HeadPoseProxies",
    "NormalizedFeatures",
    "PoseTracker",
    "GeometricNormalizer",
    "KinematicsEngine",
    "HeadPoseEstimator",
    "StabilityPresenceTimer",
    "TemporalPooler",
    "FeatureExtractor",
]
