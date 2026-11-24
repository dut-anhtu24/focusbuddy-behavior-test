"""
Unit Test: End-to-End FeatureExtractor Verification (Module 1).
Verifies that FeatureExtractor processes 30 FPS image frames, performs 3:1 temporal max-pooling,
and emits valid 16-D NormalizedFeatures ready for Module 2.
"""

import unittest
import numpy as np
from module1_extraction.src.extractor import FeatureExtractor
from module1_extraction.src.contracts import FEATURE_NAMES_16D


class TestFeatureExtractor(unittest.TestCase):
    def setUp(self):
        # Initialize extractor with CPU/lightweight settings
        self.extractor = FeatureExtractor(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=0,  # Fast model for tests
            pool_block_size=3
        )

    def test_mock_frame_flow(self):
        """Test feeding 9 synthetic blank frames (3 emitted pooled samples)."""
        self.extractor.reset()
        h, w = 480, 640
        dummy_frame = np.zeros((h, w, 3), dtype=np.uint8)

        emitted = []
        for i in range(9):
            ts = i * (1.0 / 30.0)
            sample = self.extractor.process_frame(dummy_frame, timestamp_sec=ts, is_bgr=True)
            if sample is not None:
                emitted.append(sample)

        # 9 frames with 3:1 pooling -> exactly 3 emitted samples
        self.assertEqual(len(emitted), 3)

        for s in emitted:
            self.assertEqual(s.vector_16d.shape, (16,))
            self.assertEqual(s.vector_16d.dtype, np.float32)
            self.assertEqual(len(s.feature_dict), 16)
            for name in FEATURE_NAMES_16D:
                self.assertIn(name, s.feature_dict)

        print(f"\n[TestFeatureExtractor] Successfully emitted {len(emitted)} 16-D samples from 9 frames.")


if __name__ == "__main__":
    unittest.main()
