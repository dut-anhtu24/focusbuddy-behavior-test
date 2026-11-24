"""
Head Pose Proxies Estimation for Module 1.
Computes 2D geometric proxies:
1. yaw_ratio: Asymmetry ratio based on nose-to-ear relative distances in [-1.0, 1.0].
2. pitch_drop: Vertical distance of nose relative to shoulder center (y_nose).
"""

from typing import Dict, Optional, Tuple
import numpy as np
from .contracts import HeadPoseProxies, NormalizedKeypoints


class HeadPoseEstimator:
    """
    Computes lightweight 2D anatomic head orientation proxies without requiring
    heavy 3D facial mesh or PnP solvers.
    """

    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon

    def compute(self, norm_kps: NormalizedKeypoints) -> HeadPoseProxies:
        """
        Compute yaw_ratio and pitch_drop from Virtual Body Frame normalized coordinates.

        Formula:
            d_L = ||z_nose - z_left_ear||_2
            d_R = ||z_nose - z_right_ear||_2
            yaw_ratio = (d_L - d_R) / (d_L + d_R + epsilon)

            pitch_drop = z_nose.y - z_shoulder_center.y = z_nose.y - 0.0 = z_nose.y
        """
        coords = norm_kps.coords

        # Default fallback values for unobserved or poorly tracked face
        default_yaw = 0.0
        default_pitch = -0.40  # Standard upright sitting posture

        if not norm_kps.is_valid or "nose" not in coords:
            return HeadPoseProxies(yaw_ratio=default_yaw, pitch_drop=default_pitch)

        nose = np.array(coords["nose"], dtype=np.float32)

        # Pitch drop is directly the normalized vertical coordinate of the nose
        pitch_drop = float(nose[1])

        # Yaw ratio calculation
        has_left_ear = "left_ear" in coords
        has_right_ear = "right_ear" in coords

        if has_left_ear and has_right_ear:
            left_ear = np.array(coords["left_ear"], dtype=np.float32)
            right_ear = np.array(coords["right_ear"], dtype=np.float32)

            d_L = float(np.linalg.norm(nose - left_ear))
            d_R = float(np.linalg.norm(nose - right_ear))

            denom = d_L + d_R + self.epsilon
            yaw_ratio = float((d_L - d_R) / denom)
            # Clamp strictly to [-1.0, 1.0]
            yaw_ratio = float(np.clip(yaw_ratio, -1.0, 1.0))
        elif has_left_ear and not has_right_ear:
            # Right ear occluded -> turned strongly right
            yaw_ratio = 0.60
        elif has_right_ear and not has_left_ear:
            # Left ear occluded -> turned strongly left
            yaw_ratio = -0.60
        else:
            yaw_ratio = default_yaw

        return HeadPoseProxies(
            yaw_ratio=yaw_ratio,
            pitch_drop=pitch_drop
        )
