"""
Kinematics and Kinetic Energy Computation for Module 1.
Implements Section 3.3 of Module 1.pdf:
- Joint velocity: v_{t,j} = (z_{t,j} - z_{t-1,j}) / dt
- Extremity Kinetic Energy: E_k(t) = (1 / |J_ext|) * sum_{j in J_ext} ||v_{t,j}||^2
Extremity joints: left_wrist, right_wrist, left_elbow, right_elbow.
"""

from typing import Dict, Tuple, Optional
import numpy as np
from .contracts import KinematicsData, NormalizedKeypoints

EXTREMITY_JOINTS = ["left_wrist", "right_wrist", "left_elbow", "right_elbow"]


class KinematicsEngine:
    """
    Computes joint velocities in Virtual Body Frame and extremity kinetic energy.
    """
    def __init__(self, default_fps: float = 30.0):
        self.default_fps = default_fps
        self.prev_coords: Optional[Dict[str, Tuple[float, float]]] = None
        self.prev_timestamp: Optional[float] = None

    def reset(self):
        self.prev_coords = None
        self.prev_timestamp = None

    def compute(
        self,
        current_kps: NormalizedKeypoints,
        timestamp_sec: Optional[float] = None
    ) -> KinematicsData:
        """
        Computes velocity vector per joint and aggregate kinetic energy E_k.
        """
        if timestamp_sec is None:
            timestamp_sec = current_kps.timestamp_sec
        if not current_kps.is_valid:
            self.reset()
            return KinematicsData(velocities={}, kinetic_energy=0.0)

        # Compute dt
        if self.prev_timestamp is not None and timestamp_sec > self.prev_timestamp:
            dt = timestamp_sec - self.prev_timestamp
        else:
            dt = 1.0 / self.default_fps

        dt = max(dt, 1e-4)

        velocities: Dict[str, Tuple[float, float]] = {}
        ek_sum = 0.0
        ext_count = 0

        coords = current_kps.coords

        if self.prev_coords is not None:
            for joint_name, (zx, zy) in coords.items():
                if joint_name in self.prev_coords:
                    px, py = self.prev_coords[joint_name]
                    vx = (zx - px) / dt
                    vy = (zy - py) / dt
                    velocities[joint_name] = (vx, vy)

                    if joint_name in EXTREMITY_JOINTS:
                        speed_sq = vx * vx + vy * vy
                        ek_sum += speed_sq
                        ext_count += 1

        self.prev_coords = coords
        self.prev_timestamp = timestamp_sec

        # Mean extremity kinetic energy
        kinetic_energy = float(ek_sum / max(ext_count, 1))

        return KinematicsData(
            velocities=velocities,
            kinetic_energy=kinetic_energy
        )
