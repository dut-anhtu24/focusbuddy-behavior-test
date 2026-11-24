"""
Automated Test for FocusBuddy Full Integrated Pipeline (Module 1 -> Module 2 -> Module 3).
"""

import unittest
from pathlib import Path
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
from pipeline.focus_buddy_pipeline import FocusBuddyPipeline, PipelineResult
from run_pipeline import generate_synthetic_frame


class TestFullPipeline(unittest.TestCase):
    def test_pipeline_execution(self):
        """Test end-to-end processing across 90 synthetic frames with LSTM-AE and CUSUM."""
        pipeline = FocusBuddyPipeline(
            model_type="lstm_ae",
            detector_type="cusum",
            window_size=30,  # Smaller window for fast test
            device="cpu"
        )
        pipeline.reset()

        results = []
        for i in range(90):
            frame = generate_synthetic_frame(i, width=320, height=240)
            res = pipeline.process_frame(frame, timestamp_sec=i / 30.0, is_bgr=True, render_hud=True)
            results.append(res)

        # Check total frames
        self.assertEqual(len(results), 90)

        # Every 3 frames, sample_10hz should be emitted (Temporal Max-Pooling 3:1)
        emitted_samples = [r for r in results if r.sample_10hz is not None]
        self.assertEqual(len(emitted_samples), 30)

        # After window_size (30 steps @ 10 Hz = 90 frames), m2_output should become available
        last_res = results[-1]
        self.assertIsNotNone(last_res.m2_output)
        self.assertIsInstance(last_res.m2_output.raw_error, float)
        self.assertIsInstance(last_res.m2_output.normalized_error, float)
        self.assertEqual(last_res.m2_output.feature_contributions.shape, (16,))

        # HUD frame should be rendered
        self.assertIsNotNone(last_res.hud_frame)
        self.assertEqual(last_res.hud_frame.shape, (240, 320, 3))

        print(f"\n[TestFullPipeline] Successfully processed 90 frames end-to-end through Module 1 -> Module 2 -> Module 3!")
        print(f"[TestFullPipeline] Final Z-Score: {last_res.m2_output.normalized_error:.2f} | Status: {last_res.status}")


if __name__ == "__main__":
    unittest.main()
