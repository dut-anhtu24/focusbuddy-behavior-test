"""
Geometric Invariance Normalization for Module 1.
Implements Section 3.2 of Module 1.pdf:
- Virtual Shoulder Center Origin (O_shoulder)
- Shoulder Width Gauge (Euclidean Scale S with Epsilon Clamping)
- Normalized Coordinates z_t,j = (p_t,j - O) / S
Guarantees scale and translation invariance.
"""

import math
from typing import Dict, Tuple, Optional, Union
from .contracts import Keypoint, RawKeypointPacket, NormalizedKeypoints


class GeometricNormalizer:
    """
    Transforms raw pixel / normalized MediaPipe coordinates into a Virtual Body Frame.
    Origin = Shoulder Midpoint
    Scale = Shoulder Euclidean Width
    """
    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def reset(self) -> None:
        """Reset internal state if any."""
        pass

    def normalize(
        self,
        raw_input: Union[RawKeypointPacket, Dict[str, Keypoint]],
        frame_idx: int = 0,
        timestamp_sec: float = 0.0
    ) -> NormalizedKeypoints:
        """
        Maps all available keypoints into normalized body frame.
        Accepts either a RawKeypointPacket or a dict of Keypoint objects.
        """
        if isinstance(raw_input, RawKeypointPacket):
            raw_keypoints = raw_input.keypoints
            frame_idx = raw_input.frame_idx
            timestamp_sec = raw_input.timestamp_sec
        else:
            raw_keypoints = raw_input

        # Primary reference anchors
        if "left_shoulder" not in raw_keypoints or "right_shoulder" not in raw_keypoints:
            # Fallback if shoulders missing
            return NormalizedKeypoints(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                coords={},
                shoulder_center=(0.0, 0.0),
                shoulder_width=1.0,
                raw_shoulder_center=(0.0, 0.0),
                raw_shoulder_width=1.0,
                is_valid=False
            )

        ls = raw_keypoints["left_shoulder"]
        rs = raw_keypoints["right_shoulder"]

        # 1. Virtual Shoulder Center Origin
        ox = (ls.x + rs.x) / 2.0
        oy = (ls.y + rs.y) / 2.0

        # 2. Euclidean Shoulder Width Gauge with Epsilon Clamping
        dx = rs.x - ls.x
        dy = rs.y - ls.y
        s = math.sqrt(dx * dx + dy * dy)
        s_clamped = max(s, self.eps)

        # 3. Normalized 2D Coordinates z_t,j
        norm_coords: Dict[str, Tuple[float, float]] = {}
        for name, kp in raw_keypoints.items():
            zx = (kp.x - ox) / s_clamped
            zy = (kp.y - oy) / s_clamped
            norm_coords[name] = (zx, zy)

        return NormalizedKeypoints(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            coords=norm_coords,
            shoulder_center=(0.0, 0.0),
            shoulder_width=1.0,
            raw_shoulder_center=(ox, oy),
            raw_shoulder_width=s,
            is_valid=True
        )
