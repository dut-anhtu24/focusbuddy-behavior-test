"""
Unit Invariance Test: Scale Invariance (Module 1).
Verifies that changing distance to camera (e.g. shoulder width 300px vs 100px - 3x zoom)
yields identical normalized coordinates in the Virtual Body Frame with error < 1e-5.
"""

import unittest
import numpy as np
from module1_extraction.src.contracts import Keypoint, RawKeypointPacket
from module1_extraction.src.geometric_normalizer import GeometricNormalizer


class TestScaleInvariance(unittest.TestCase):
    def setUp(self):
        self.normalizer = GeometricNormalizer()

    def _create_synthetic_pose(self, center_x: float, center_y: float, shoulder_width: float) -> RawKeypointPacket:
        """Create an artificial 2D pose with arbitrary shoulder scale and position."""
        half_w = shoulder_width / 2.0
        # Realistic proportions relative to shoulder width
        kps = {
            "left_shoulder": Keypoint(x=center_x - half_w, y=center_y),
            "right_shoulder": Keypoint(x=center_x + half_w, y=center_y),
            "nose": Keypoint(x=center_x, y=center_y - 0.42 * shoulder_width),
            "left_ear": Keypoint(x=center_x - 0.25 * shoulder_width, y=center_y - 0.40 * shoulder_width),
            "right_ear": Keypoint(x=center_x + 0.25 * shoulder_width, y=center_y - 0.40 * shoulder_width),
            "left_elbow": Keypoint(x=center_x - 0.70 * shoulder_width, y=center_y + 0.50 * shoulder_width),
            "right_elbow": Keypoint(x=center_x + 0.70 * shoulder_width, y=center_y + 0.50 * shoulder_width),
            "left_wrist": Keypoint(x=center_x - 0.45 * shoulder_width, y=center_y + 0.85 * shoulder_width),
            "right_wrist": Keypoint(x=center_x + 0.45 * shoulder_width, y=center_y + 0.85 * shoulder_width),
        }
        return RawKeypointPacket(
            frame_idx=0,
            timestamp_sec=0.0,
            keypoints=kps,
            is_detected=True,
            mean_confidence=0.98
        )

    def test_3x_scale_invariance(self):
        """Test invariant coordinates when user sits near (300px) vs far (100px)."""
        # Near user (300 px shoulder width)
        pose_near = self._create_synthetic_pose(center_x=640.0, center_y=360.0, shoulder_width=300.0)
        norm_near = self.normalizer.normalize(pose_near)

        # Far user (100 px shoulder width - 3x zoom out / 300% distance)
        pose_far = self._create_synthetic_pose(center_x=640.0, center_y=360.0, shoulder_width=100.0)
        norm_far = self.normalizer.normalize(pose_far)

        self.assertTrue(norm_near.is_valid)
        self.assertTrue(norm_far.is_valid)

        # 1. Check normalized shoulder width is strictly 1.0
        self.assertAlmostEqual(norm_near.shoulder_width, 1.0, places=5)
        self.assertAlmostEqual(norm_far.shoulder_width, 1.0, places=5)

        # 2. Check maximum coordinate deviation across all landmarks
        max_diff = 0.0
        for name in norm_near.coords:
            near_pt = np.array(norm_near.coords[name])
            far_pt = np.array(norm_far.coords[name])
            diff = float(np.linalg.norm(near_pt - far_pt))
            max_diff = max(max_diff, diff)

        print(f"\n[TestScaleInvariance] Max coordinate deviation between 300px and 100px scale: {max_diff:.2e}")
        self.assertLess(max_diff, 1e-5, f"Scale invariance error {max_diff} exceeded tolerance 1e-5!")


if __name__ == "__main__":
    unittest.main()
