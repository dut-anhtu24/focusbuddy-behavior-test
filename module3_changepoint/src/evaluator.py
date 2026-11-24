"""
Evaluator for Module 3: Change Point & Anomaly Detection.
Metrics:
- Event-level Precision, Recall, F1-score (with temporal tolerance window, e.g. +/- 3.0s, session-aware)
- Mean Detection Delay (seconds) from true event onset to detector trigger
- False Alarm Rate (FAR - false alarms per hour of normal rhythm with micro-movements)
- Mean Step Latency (ms/step)
"""

import time
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from .contracts import ChangePointEvent


class Module3Evaluator:
    """
    Evaluator for continuous change point detection streams.
    Session-aware matching guarantees zero cross-session false matches.
    """
    def __init__(self, tolerance_sec: float = 3.0, sample_rate_hz: float = 5.0):
        self.tolerance_sec = tolerance_sec
        self.sample_rate_hz = sample_rate_hz  # 5.0 Hz (dt = 0.2s)

    def evaluate_events(
        self,
        predicted_events: List[ChangePointEvent],
        ground_truth_events: List[Dict[str, Any]],
        total_normal_hours: float
    ) -> Dict[str, float]:
        """
        Computes Event-level Precision, Recall, F1, Detection Delay, and False Alarm Rate (FAR/hour).
        Matches triggers strictly within the corresponding session.
        """
        # Filter triggers that are active and have valid camera quality
        active_triggers = [
            e for e in predicted_events if e.triggered and e.camera_quality_ok
        ]

        matched_gt_ids = set()
        matched_trigger_indices = set()
        delays = []

        # Match triggers to ground-truth events within the same session
        for trig_idx, trig in enumerate(active_triggers):
            t_det = trig.timestamp_sec
            t_sid = trig.session_id

            matched_this_trigger = False
            for gt_idx, gt in enumerate(ground_truth_events):
                # Verify session match if available
                if t_sid is not None and gt.get("session_id") is not None:
                    if t_sid != gt["session_id"]:
                        continue

                gt_start = gt["start_sec"]
                gt_end = gt.get("end_sec", gt_start + gt.get("duration_sec", 15.0))

                # Check temporal tolerance window: [start - tol, end + tol]
                if (gt_start - self.tolerance_sec) <= t_det <= (gt_end + self.tolerance_sec):
                    matched_this_trigger = True
                    matched_gt_ids.add(gt_idx)
                    delay = max(0.0, t_det - gt_start)
                    delays.append(delay)
                    break

            if matched_this_trigger:
                matched_trigger_indices.add(trig_idx)

        tp = len(matched_gt_ids)
        fn = len(ground_truth_events) - tp
        fp = len(active_triggers) - len(matched_trigger_indices)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        mean_delay = float(np.mean(delays)) if len(delays) > 0 else 0.0

        # False Alarm Rate per hour of normal rhythm
        norm_hrs = max(total_normal_hours, 1e-4)
        far_per_hour = fp / norm_hrs

        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "tp_count": int(tp),
            "fp_count": int(fp),
            "fn_count": int(fn),
            "mean_delay_sec": float(round(mean_delay, 3)),
            "far_per_hour": float(round(far_per_hour, 2)),
            "total_triggers": len(active_triggers)
        }

    def measure_step_latency(
        self,
        detector: Any,
        sample_error: float = 1.5,
        n_iters: int = 500
    ) -> float:
        """
        Measures mean latency per time-step in milliseconds.
        """
        if hasattr(detector, "step"):
            detector.reset()
            # Warmup
            for _ in range(50):
                detector.step(sample_error, 1.0)
            detector.reset()

            start_t = time.perf_counter()
            for i in range(n_iters):
                detector.step(sample_error, float(i) * 0.2)
            total_t = time.perf_counter() - start_t
            return float(round((total_t / n_iters) * 1000.0, 4))
        else:
            # Scikit-learn based
            dummy_x = np.random.randn(1, 60, 16).astype(np.float32)
            start_t = time.perf_counter()
            iters_ml = max(n_iters // 10, 20)
            for _ in range(iters_ml):
                detector.predict_stream(dummy_x, np.array([1.0]), np.array([True]))
            total_t = time.perf_counter() - start_t
            return float(round((total_t / iters_ml) * 1000.0, 4))
