"""
Unit Invariance Test: Translation Invariance (Module 1).
Verifies that shifting user position in camera frame (e.g. center (640, 360) vs offset (940, 560))
results in identical coordinates in Virtual Body Frame with center at (0, 0) and error < 1e-6.
"""

import unittest
import numpy as np
from module1_extraction.src.contracts import Keypoint, RawKeypointPacket
from module1_extraction.src.geometric_normalizer import GeometricNormalizer


class TestTranslationInvariance(unittest.TestCase):
    def setUp(self):
        self.normalizer = GeometricNormalizer()

    def _create_synthetic_pose(self, center_x: float, center_y: float, shoulder_width: float = 200.0) -> RawKeypointPacket:
        """Create artificial pose at a specific 2D center position."""
        half_w = shoulder_width / 2.0
        kps = {
            "left_shoulder": Keypoint(x=center_x - half_w, y=center_y),
            "right_shoulder": Keypoint(x=center_x + half_w, y=center_y),
            "nose": Keypoint(x=center_x, y=center_y - 0.40 * shoulder_width),
            "left_elbow": Keypoint(x=center_x - 0.65 * shoulder_width, y=center_y + 0.45 * shoulder_width),
            "right_elbow": Keypoint(x=center_x + 0.65 * shoulder_width, y=center_y + 0.45 * shoulder_width),
            "left_wrist": Keypoint(x=center_x - 0.40 * shoulder_width, y=center_y + 0.80 * shoulder_width),
            "right_wrist": Keypoint(x=center_x + 0.40 * shoulder_width, y=center_y + 0.80 * shoulder_width),
        }
        return RawKeypointPacket(
            frame_idx=0,
            timestamp_sec=0.0,
            keypoints=kps,
            is_detected=True,
            mean_confidence=0.95
        )

    def test_translation_invariance(self):
        """Test shift across camera view: center (640, 360) -> shifted (940, 560)."""
        # Sitting centered in video frame
        pose_center = self._create_synthetic_pose(center_x=640.0, center_y=360.0)
        norm_center = self.normalizer.normalize(pose_center)

        # Sitting shifted +300px right, +200px down (e.g. leaning or seated on side)
        pose_shifted = self._create_synthetic_pose(center_x=940.0, center_y=560.0)
        norm_shifted = self.normalizer.normalize(pose_shifted)

        # 1. Virtual Shoulder Center must be strictly (0, 0)
        self.assertAlmostEqual(norm_center.shoulder_center[0], 0.0, places=6)
        self.assertAlmostEqual(norm_center.shoulder_center[1], 0.0, places=6)
        self.assertAlmostEqual(norm_shifted.shoulder_center[0], 0.0, places=6)
        self.assertAlmostEqual(norm_shifted.shoulder_center[1], 0.0, places=6)

        # 2. Maximum coordinate deviation must be virtually 0.0 (< 1e-6)
        max_diff = 0.0
        for name in norm_center.coords:
            p_c = np.array(norm_center.coords[name])
            p_s = np.array(norm_shifted.coords[name])
            diff = float(np.linalg.norm(p_c - p_s))
            max_diff = max(max_diff, diff)

        print(f"\n[TestTranslationInvariance] Max coordinate deviation after (dx=+300, dy=+200): {max_diff:.2e}")
        self.assertLess(max_diff, 1e-6, f"Translation invariance error {max_diff} exceeded tolerance 1e-6!")


if __name__ == "__main__":
    unittest.main()
