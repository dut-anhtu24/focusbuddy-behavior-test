"""
Unit Test: Temporal Max-Pooling vs Decimation (Module 1).
Demonstrates that 3:1 Max-Pooling by Extremity Kinetic Energy strictly preserves
transient micro-movement spikes (fidgeting, jerk) that naive decimation (subsampling) completely loses.
"""

import unittest
import numpy as np
from module1_extraction.src.contracts import NormalizedFeatures
from module1_extraction.src.temporal_pooler import TemporalPooler


class TestTemporalPooling(unittest.TestCase):
    def setUp(self):
        self.pooler = TemporalPooler(block_size=3)

    def _make_dummy_feature(self, frame_idx: int, ek: float) -> NormalizedFeatures:
        """Create a mock 16-D feature with specific kinetic energy."""
        vec = np.zeros(16, dtype=np.float32)
        vec[10] = ek  # kinetic_energy index
        return NormalizedFeatures(
            frame_idx=frame_idx,
            timestamp_sec=frame_idx / 30.0,
            vector_16d=vec,
            is_valid=True,
            feature_dict={"kinetic_energy": ek}
        )

    def test_spike_preservation_vs_decimation(self):
        """
        Simulate a 3-frame block where:
        Frame 0: Quiet (Ek = 0.01)
        Frame 1: Transient fidgeting spike (Ek = 0.45)
        Frame 2: Quiet (Ek = 0.02)
        """
        f0 = self._make_dummy_feature(0, ek=0.01)
        f1 = self._make_dummy_feature(1, ek=0.45)  # The critical micro-movement
        f2 = self._make_dummy_feature(2, ek=0.02)

        # Naive decimation (selecting 1st frame f0 or 3rd frame f2)
        decimated_sample = f0
        self.assertAlmostEqual(decimated_sample.vector_16d[10], 0.01)
        print(f"\n[TestTemporalPooling] Naive Decimation selected Ek: {decimated_sample.vector_16d[10]} (MISSED SPIKE 0.45)")

        # Temporal Max-Pooling over the 3-frame block
        res0 = self.pooler.push(f0, kinetic_energy=0.01)
        self.assertIsNone(res0)  # Buffering frame 0

        res1 = self.pooler.push(f1, kinetic_energy=0.45)
        self.assertIsNone(res1)  # Buffering frame 1

        res2 = self.pooler.push(f2, kinetic_energy=0.02)
        self.assertIsNotNone(res2)  # Emits pooled frame!

        pooled_sample = res2
        print(f"[TestTemporalPooling] Max-Pooling selected Frame {pooled_sample.frame_idx} with Ek: {pooled_sample.vector_16d[10]}")

        # Verify that Max-Pooling caught the peak frame (Frame 1)
        self.assertEqual(pooled_sample.frame_idx, 1)
        self.assertAlmostEqual(pooled_sample.vector_16d[10], 0.45)
        self.assertEqual(self.pooler.emitted_count, 1)


if __name__ == "__main__":
    unittest.main()
