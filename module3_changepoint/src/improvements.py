"""
Module 3 Pipeline Improvements:
1. Quality-gated & Micro-motion Debounce / Persistence Filter:
   Suppresses transient 1-3s micro-movements and sensor jitter by requiring
   persistent deviation across K consecutive steps with cooldown control.
2. Adaptive / Context-aware Dynamic Thresholding:
   Maintains running baseline stats (mean and mean absolute deviation) during
   normal sitting to dynamically adapt control limits to personal noise levels.
3. Multi-signal / Contribution-aware Change Confirmation:
   Verifies whether the deviation is driven by actual upper-body posture change
   (pitch_drop, yaw_ratio, nose_y) rather than isolated peripheral wrist movements.
4. Hybrid Sequential Detectors:
   AdaptiveCUSUMDetector and AdaptiveEWMADetector integrating all three components.
"""

import math
from typing import Dict, List, Optional, Tuple, Literal
import numpy as np
from .contracts import ChangePointEvent


# ---------------------------------------------------------------------------
# 1. Persistence & Quality-gated Debounce Filter
# ---------------------------------------------------------------------------

class PersistenceFilter:
    """
    Debounces transient spikes and sensor dropouts:
    - Requires continuous anomalous signal for >= min_persistence steps.
    - Suppresses triggers if camera_quality_ok is False.
    - Enforces cooldown after a confirmed event to avoid alarm storms.
    """
    def __init__(
        self,
        min_persistence: int = 3,  # 3 steps @ 5 Hz = 0.6s
        cooldown_steps: int = 15,  # 15 steps @ 5 Hz = 3.0s
        recovery_steps: int = 2
    ):
        self.min_persistence = min_persistence
        self.cooldown_steps = cooldown_steps
        self.recovery_steps = recovery_steps
        self.reset()

    def reset(self):
        self.consecutive_anom = 0
        self.consecutive_norm = 0
        self.cooldown_counter = 0

    def update(self, is_candidate: bool, camera_quality_ok: bool) -> bool:
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        if not camera_quality_ok:
            self.consecutive_anom = 0
            return False

        if is_candidate:
            self.consecutive_anom += 1
            self.consecutive_norm = 0
        else:
            self.consecutive_norm += 1
            if self.consecutive_norm >= self.recovery_steps:
                self.consecutive_anom = 0

        # Trigger only when persistence condition is met and cooldown expired
        if self.consecutive_anom >= self.min_persistence and self.cooldown_counter == 0:
            self.cooldown_counter = self.cooldown_steps
            return True

        return False


# ---------------------------------------------------------------------------
# 2. Adaptive / Context-aware Threshold Manager
# ---------------------------------------------------------------------------

class AdaptiveThresholdManager:
    """
    Tracks running personal baseline mean and spread dynamically during normal sitting:
    mu_t = (1 - alpha) * mu_{t-1} + alpha * e_t
    mad_t = (1 - alpha) * mad_{t-1} + alpha * |e_t - mu_t|
    threshold = mu_t + L * mad_t
    """
    def __init__(
        self,
        base_threshold: float = 3.5,
        alpha: float = 0.05,
        L: float = 3.0,
        min_threshold: float = 2.0,
        max_threshold: float = 8.0
    ):
        self.base_threshold = base_threshold
        self.alpha = alpha
        self.L = L
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.reset()

    def reset(self):
        self.running_mu = 0.0
        self.running_mad = 1.0

    def update(self, error_val: float, is_normal: bool) -> float:
        if is_normal and np.isfinite(error_val):
            # Update only during normal, non-anomalous steps to prevent pollution
            self.running_mu = (1.0 - self.alpha) * self.running_mu + self.alpha * error_val
            dev = abs(error_val - self.running_mu)
            self.running_mad = (1.0 - self.alpha) * self.running_mad + self.alpha * dev

        adapted_th = self.running_mu + self.L * (1.4826 * self.running_mad)
        return float(np.clip(adapted_th, self.min_threshold, self.max_threshold))


# ---------------------------------------------------------------------------
# 3. Multi-signal / Contribution-aware Posture Confirmation Gate
# ---------------------------------------------------------------------------

class ContributionAwareGate:
    """
    Verifies that an error spike is driven by genuine postural change
    (head pose drop, trunk leaning, neck yaw) rather than isolated peripheral hand/wrist motion.
    """
    def __init__(
        self,
        posture_feature_indices: Optional[List[int]] = None,
        min_posture_ratio: float = 0.30
    ):
        # 1: nose_y, 11: yaw_ratio, 12: pitch_drop, 13: posture_stability_sec
        if posture_feature_indices is None:
            self.posture_indices = [1, 11, 12, 13]
        else:
            self.posture_indices = posture_feature_indices
        self.min_posture_ratio = min_posture_ratio

    def verify(self, feature_contrib: Optional[np.ndarray]) -> Tuple[bool, float]:
        if feature_contrib is None or len(feature_contrib) == 0:
            return True, 1.0

        total_contrib = float(np.sum(feature_contrib)) + 1e-8
        posture_contrib = float(np.sum(feature_contrib[self.posture_indices]))
        ratio = posture_contrib / total_contrib

        is_postural = (ratio >= self.min_posture_ratio)
        return is_postural, ratio


# ---------------------------------------------------------------------------
# 4. Hybrid Adaptive CUSUM Detector
# ---------------------------------------------------------------------------

class AdaptiveCUSUMDetector:
    """
    Hybrid Change Point Detector combining:
    - Tabular CUSUM accumulator
    - Adaptive Context-aware Thresholding
    - Persistence & Debounce Filtering (suppresses 1-3s micro-motions)
    - Contribution-aware Posture Gating (filters peripheral arm twitching)
    """
    def __init__(
        self,
        k: float = 0.5,
        base_h: float = 3.8,
        min_persistence: int = 3,
        cooldown_steps: int = 15,
        min_posture_ratio: float = 0.28,
        dt_sec: float = 0.2
    ):
        self.k = k
        self.base_h = base_h
        self.dt_sec = dt_sec
        self.persistence = PersistenceFilter(min_persistence=min_persistence, cooldown_steps=cooldown_steps)
        self.threshold_mgr = AdaptiveThresholdManager(base_threshold=base_h, alpha=0.03, L=2.8)
        self.posture_gate = ContributionAwareGate(min_posture_ratio=min_posture_ratio)
        self.reset()

    def reset(self):
        self.s_pos = 0.0
        self.persistence.reset()
        self.threshold_mgr.reset()
        self.current_session = None

    def step(
        self,
        error_val: float,
        timestamp_sec: float,
        feature_contrib: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        camera_quality_ok: bool = True,
        session_id: Optional[str] = None
    ) -> ChangePointEvent:
        if session_id != self.current_session:
            self.current_session = session_id
            self.s_pos = 0.0
            self.persistence.reset()

        # Update adaptive threshold based on current normal rhythm
        current_th = self.threshold_mgr.update(error_val, is_normal=(self.s_pos < 1.0))

        # CUSUM accumulation
        self.s_pos = max(0.0, self.s_pos + (error_val - self.k))

        # Raw candidate: CUSUM exceeds adaptive threshold
        is_candidate = (self.s_pos > current_th)

        # Contribution gate check: ensure deviation has posture component
        is_postural, posture_ratio = self.posture_gate.verify(feature_contrib)
        valid_candidate = is_candidate and is_postural

        # Debounce filter confirmation
        triggered = self.persistence.update(valid_candidate, camera_quality_ok)

        top_features = []
        if triggered:
            self.s_pos = 0.0  # Reset upon alarm
            if feature_contrib is not None and feature_names is not None:
                top_indices = np.argsort(feature_contrib)[-3:][::-1]
                top_features = [feature_names[i] for i in top_indices]

        return ChangePointEvent(
            triggered=triggered,
            timestamp_sec=timestamp_sec,
            score=float(self.s_pos),
            direction="increase",
            duration_sec=0.0,
            top_contributing_features=top_features,
            camera_quality_ok=camera_quality_ok,
            session_id=session_id
        )


# ---------------------------------------------------------------------------
# 5. Hybrid Adaptive EWMA Detector
# ---------------------------------------------------------------------------

class AdaptiveEWMADetector:
    """
    Hybrid EWMA Detector combining:
    - Moving average with dynamic control limits
    - Persistence Debounce Filter (suppresses 1-3s micro-motions)
    - Contribution-aware Posture Gating
    """
    def __init__(
        self,
        lambda_param: float = 0.15,
        L: float = 2.8,
        min_persistence: int = 3,
        cooldown_steps: int = 15,
        min_posture_ratio: float = 0.28,
        dt_sec: float = 0.2
    ):
        self.lambda_param = lambda_param
        self.L = L
        self.dt_sec = dt_sec
        self.persistence = PersistenceFilter(min_persistence=min_persistence, cooldown_steps=cooldown_steps)
        self.posture_gate = ContributionAwareGate(min_posture_ratio=min_posture_ratio)
        self.reset()

    def reset(self):
        self.z = 0.0
        self.t = 0
        self.persistence.reset()
        self.current_session = None

    def step(
        self,
        error_val: float,
        timestamp_sec: float,
        feature_contrib: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        camera_quality_ok: bool = True,
        session_id: Optional[str] = None
    ) -> ChangePointEvent:
        if session_id != self.current_session:
            self.current_session = session_id
            self.z = 0.0
            self.t = 0
            self.persistence.reset()

        self.t += 1
        self.z = self.lambda_param * error_val + (1.0 - self.lambda_param) * self.z

        # Dynamic control limit
        term = 1.0 - (1.0 - self.lambda_param) ** (2 * self.t)
        sigma_zt = math.sqrt((self.lambda_param / (2.0 - self.lambda_param)) * term)
        ucl = self.L * sigma_zt

        is_candidate = (self.z > ucl)
        is_postural, _ = self.posture_gate.verify(feature_contrib)
        valid_candidate = is_candidate and is_postural

        triggered = self.persistence.update(valid_candidate, camera_quality_ok)

        top_features = []
        if triggered:
            if feature_contrib is not None and feature_names is not None:
                top_indices = np.argsort(feature_contrib)[-3:][::-1]
                top_features = [feature_names[i] for i in top_indices]

        return ChangePointEvent(
            triggered=triggered,
            timestamp_sec=timestamp_sec,
            score=float(self.z - ucl),
            direction="increase",
            duration_sec=0.0,
            top_contributing_features=top_features,
            camera_quality_ok=camera_quality_ok,
            session_id=session_id
        )
