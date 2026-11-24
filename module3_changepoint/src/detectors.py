"""
Change Point & Anomaly Detectors for Module 3.
Implements:
1. CUSUMDetector (Tabular CUSUM with cooldown & reset)
2. EWMADetector (Exponentially Weighted Moving Average with dynamic control limits)
3. BOCPDDetector (Bayesian Online Change Point Detection with Student-t Likelihood in Log-Space)
4. IsolationForestDetector (Unsupervised Tree Isolation on window summary features)
5. OneClassSVMDetector (RBF-kernel Support Vector Frontier on window summary features)
"""

import math
from typing import Dict, List, Optional, Tuple, Literal
import numpy as np
from scipy import stats
from scipy.special import logsumexp
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from .contracts import ChangePointEvent


# ---------------------------------------------------------------------------
# 1. CUSUM Detector
# ---------------------------------------------------------------------------

class CUSUMDetector:
    """
    Tabular CUSUM (Cumulative Sum) Detector for normalized error stream.
    S_t = max(0, S_{t-1} + (e_t - k))
    Triggers when S_t > h.
    """
    def __init__(
        self,
        k: float = 0.5,
        h: float = 4.0,
        cooldown_steps: int = 15,
        dt_sec: float = 0.2
    ):
        self.k = k
        self.h = h
        self.cooldown_steps = cooldown_steps
        self.dt_sec = dt_sec
        self.reset()

    def reset(self):
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.cooldown_counter = 0
        self.active_event_start_time = None

    def step(
        self,
        error_val: float,
        timestamp_sec: float,
        feature_contrib: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        camera_quality_ok: bool = True,
        session_id: Optional[str] = None
    ) -> ChangePointEvent:
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        # Tabular cumulative sum for positive deviation
        self.s_pos = max(0.0, self.s_pos + (error_val - self.k))
        self.s_neg = max(0.0, self.s_neg - (error_val + self.k))

        triggered = False
        duration_sec = 0.0
        direction: Literal["increase", "decrease", "shift"] = "increase"
        top_features = []

        if self.s_pos > self.h and self.cooldown_counter == 0 and camera_quality_ok:
            triggered = True
            self.cooldown_counter = self.cooldown_steps
            if self.active_event_start_time is None:
                self.active_event_start_time = timestamp_sec
            duration_sec = max(0.0, timestamp_sec - self.active_event_start_time)
            self.s_pos = 0.0  # Reset upon alarm

            if feature_contrib is not None and feature_names is not None:
                top_indices = np.argsort(feature_contrib)[-3:][::-1]
                top_features = [feature_names[i] for i in top_indices]
        else:
            if self.s_pos == 0.0:
                self.active_event_start_time = None

        return ChangePointEvent(
            triggered=triggered,
            timestamp_sec=timestamp_sec,
            score=float(self.s_pos),
            direction=direction,
            duration_sec=duration_sec,
            top_contributing_features=top_features,
            camera_quality_ok=camera_quality_ok,
            session_id=session_id
        )


# ---------------------------------------------------------------------------
# 2. EWMA Detector
# ---------------------------------------------------------------------------

class EWMADetector:
    """
    Exponentially Weighted Moving Average (EWMA) Control Chart.
    Z_t = lambda * e_t + (1 - lambda) * Z_{t-1}
    sigma_{Z_t}^2 = sigma_0^2 * (lambda / (2 - lambda)) * [1 - (1 - lambda)^(2t)]
    Triggers when Z_t > mu_0 + L * sigma_{Z_t}.
    """
    def __init__(
        self,
        lambda_param: float = 0.15,
        L: float = 2.8,
        mu_0: float = 0.0,
        sigma_0: float = 1.0,
        cooldown_steps: int = 15,
        dt_sec: float = 0.2
    ):
        self.lambda_param = lambda_param
        self.L = L
        self.mu_0 = mu_0
        self.sigma_0 = sigma_0
        self.cooldown_steps = cooldown_steps
        self.dt_sec = dt_sec
        self.reset()

    def reset(self):
        self.z = self.mu_0
        self.t = 0
        self.cooldown_counter = 0

    def step(
        self,
        error_val: float,
        timestamp_sec: float,
        feature_contrib: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        camera_quality_ok: bool = True,
        session_id: Optional[str] = None
    ) -> ChangePointEvent:
        self.t += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        self.z = self.lambda_param * error_val + (1.0 - self.lambda_param) * self.z

        # Dynamic control limit
        term = 1.0 - (1.0 - self.lambda_param) ** (2 * self.t)
        sigma_zt = self.sigma_0 * math.sqrt((self.lambda_param / (2.0 - self.lambda_param)) * term)
        ucl = self.mu_0 + self.L * sigma_zt

        triggered = False
        top_features = []

        if self.z > ucl and self.cooldown_counter == 0 and camera_quality_ok:
            triggered = True
            self.cooldown_counter = self.cooldown_steps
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


# ---------------------------------------------------------------------------
# 3. BOCPD Detector (Log-Space Fixed with Prior Predictive Likelihood)
# ---------------------------------------------------------------------------

class BOCPDDetector:
    """
    Bayesian Online Change Point Detection (Adams & MacKay, 2007).
    Corrected formulation: Computes run-length posteriors in LOG-SPACE using
    prior predictive likelihood for r=0, preventing underflow collapse.
    Triggers when change point probability P(r_t = 0) >= cp_threshold.
    """
    def __init__(
        self,
        hazard_lambda: float = 60.0,
        mu_0: float = 0.0,
        kappa_0: float = 1.0,
        alpha_0: float = 1.0,
        beta_0: float = 1.0,
        cp_threshold: float = 0.25,
        cooldown_steps: int = 15,
        max_run_length: int = 150
    ):
        self.hazard = 1.0 / hazard_lambda
        self.mu_0 = mu_0
        self.kappa_0 = kappa_0
        self.alpha_0 = alpha_0
        self.beta_0 = beta_0
        self.cp_threshold = cp_threshold
        self.cooldown_steps = cooldown_steps
        self.max_run_length = max_run_length
        self.reset()

    def reset(self):
        self.log_r = np.array([0.0])  # log(1.0) = 0.0
        self.mu_t = np.array([self.mu_0])
        self.kappa_t = np.array([self.kappa_0])
        self.alpha_t = np.array([self.alpha_0])
        self.beta_t = np.array([self.beta_0])
        self.cooldown_counter = 0

    def step(
        self,
        error_val: float,
        timestamp_sec: float,
        feature_contrib: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        camera_quality_ok: bool = True,
        session_id: Optional[str] = None
    ) -> ChangePointEvent:
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        # Clip extreme values to prevent unbounded gradient explosion
        x_clip = float(np.clip(error_val, -8.0, 15.0))

        # 1. Predictive probabilities for current run lengths via Student-t
        df = 2.0 * self.alpha_t
        scale = np.sqrt(self.beta_t * (self.kappa_t + 1.0) / (self.alpha_t * self.kappa_t))
        scale = np.maximum(scale, 1e-4)
        log_pred = stats.t.logpdf(x_clip, df=df, loc=self.mu_t, scale=scale)

        # 2. Growth probabilities under existing run lengths
        log_growth = self.log_r + log_pred + np.log(max(1.0 - self.hazard, 1e-8))

        # 3. Prior predictive probability for r=0 (new regime)
        df_0 = 2.0 * self.alpha_0
        scale_0 = np.sqrt(self.beta_0 * (self.kappa_0 + 1.0) / (self.alpha_0 * self.kappa_0))
        log_pred_0 = float(stats.t.logpdf(x_clip, df=df_0, loc=self.mu_0, scale=scale_0))

        # 4. Change point probability: sum over previous run lengths * hazard * prior_pred
        log_cp = logsumexp(self.log_r + np.log(self.hazard)) + log_pred_0

        # 5. Concatenate and normalize in log space
        log_r_new = np.concatenate([[log_cp], log_growth])
        log_r_new -= logsumexp(log_r_new)

        # Truncate if exceeding max_run_length
        if len(log_r_new) > self.max_run_length:
            log_r_new = log_r_new[:self.max_run_length]
            log_r_new -= logsumexp(log_r_new)

        self.log_r = log_r_new
        p_cp = float(np.exp(self.log_r[0]))

        # 6. Update hyper-parameters
        new_mu = (self.kappa_t * self.mu_t + x_clip) / (self.kappa_t + 1.0)
        new_kappa = self.kappa_t + 1.0
        new_alpha = self.alpha_t + 0.5
        new_beta = self.beta_t + (self.kappa_t * (x_clip - self.mu_t) ** 2) / (2.0 * (self.kappa_t + 1.0))

        self.mu_t = np.concatenate([[self.mu_0], new_mu])[:len(self.log_r)]
        self.kappa_t = np.concatenate([[self.kappa_0], new_kappa])[:len(self.log_r)]
        self.alpha_t = np.concatenate([[self.alpha_0], new_alpha])[:len(self.log_r)]
        self.beta_t = np.concatenate([[self.beta_0], new_beta])[:len(self.log_r)]

        triggered = False
        top_features = []

        if p_cp >= self.cp_threshold and self.cooldown_counter == 0 and camera_quality_ok:
            triggered = True
            self.cooldown_counter = self.cooldown_steps
            if feature_contrib is not None and feature_names is not None:
                top_indices = np.argsort(feature_contrib)[-3:][::-1]
                top_features = [feature_names[i] for i in top_indices]

        return ChangePointEvent(
            triggered=triggered,
            timestamp_sec=timestamp_sec,
            score=p_cp,
            direction="shift",
            duration_sec=0.0,
            top_contributing_features=top_features,
            camera_quality_ok=camera_quality_ok,
            session_id=session_id
        )


# ---------------------------------------------------------------------------
# 4. Isolation Forest Detector (Direct on Window Summary Features)
# ---------------------------------------------------------------------------

class IsolationForestDetector:
    """
    Isolation Forest applied directly on window summary features (non-deep-learning benchmark).
    """
    def __init__(self, n_estimators: int = 100, contamination: float = 0.20, threshold: float = 0.55):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
            n_jobs=-1
        )
        self.threshold = threshold
        self.fitted = False

    def extract_summary_features(self, X_windows: np.ndarray) -> np.ndarray:
        means = np.mean(X_windows, axis=1)  # (N, 16)
        stds = np.std(X_windows, axis=1)    # (N, 16)
        return np.concatenate([means, stds], axis=1)

    def fit(self, X_train_windows: np.ndarray):
        feats = self.extract_summary_features(X_train_windows)
        self.model.fit(feats)
        self.fitted = True
        return self

    def predict_stream(
        self,
        X_windows: np.ndarray,
        timestamps: np.ndarray,
        camera_quality_ok: np.ndarray,
        session_ids: Optional[np.ndarray] = None,
        cooldown_steps: int = 15
    ) -> List[ChangePointEvent]:
        feats = self.extract_summary_features(X_windows)
        raw_scores = -self.model.score_samples(feats)
        scores_norm = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)

        events = []
        cooldown = 0
        current_session = None

        for i in range(len(scores_norm)):
            s_id = str(session_ids[i]) if session_ids is not None else None
            if s_id != current_session:
                current_session = s_id
                cooldown = 0

            if cooldown > 0:
                cooldown -= 1
            score = float(scores_norm[i])
            triggered = (score > self.threshold) and (cooldown == 0) and bool(camera_quality_ok[i])
            if triggered:
                cooldown = cooldown_steps

            events.append(ChangePointEvent(
                triggered=triggered,
                timestamp_sec=float(timestamps[i]),
                score=score,
                direction="shift",
                duration_sec=0.0,
                camera_quality_ok=bool(camera_quality_ok[i]),
                session_id=s_id
            ))
        return events


# ---------------------------------------------------------------------------
# 5. One-Class SVM Detector (Direct on Window Summary Features)
# ---------------------------------------------------------------------------

class OneClassSVMDetector:
    """
    One-Class SVM with RBF kernel on window summary features (non-deep-learning benchmark).
    """
    def __init__(self, nu: float = 0.08, gamma: str = "scale", threshold: float = 0.0):
        self.model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
        self.threshold = threshold
        self.fitted = False

    def extract_summary_features(self, X_windows: np.ndarray) -> np.ndarray:
        means = np.mean(X_windows, axis=1)
        stds = np.std(X_windows, axis=1)
        return np.concatenate([means, stds], axis=1)

    def fit(self, X_train_windows: np.ndarray):
        feats = self.extract_summary_features(X_train_windows)
        self.model.fit(feats)
        self.fitted = True
        return self

    def predict_stream(
        self,
        X_windows: np.ndarray,
        timestamps: np.ndarray,
        camera_quality_ok: np.ndarray,
        session_ids: Optional[np.ndarray] = None,
        cooldown_steps: int = 15
    ) -> List[ChangePointEvent]:
        feats = self.extract_summary_features(X_windows)
        dec_scores = -self.model.decision_function(feats)

        events = []
        cooldown = 0
        current_session = None

        for i in range(len(dec_scores)):
            s_id = str(session_ids[i]) if session_ids is not None else None
            if s_id != current_session:
                current_session = s_id
                cooldown = 0

            if cooldown > 0:
                cooldown -= 1
            score = float(dec_scores[i])
            triggered = (score > self.threshold) and (cooldown == 0) and bool(camera_quality_ok[i])
            if triggered:
                cooldown = cooldown_steps

            events.append(ChangePointEvent(
                triggered=triggered,
                timestamp_sec=float(timestamps[i]),
                score=score,
                direction="shift",
                duration_sec=0.0,
                camera_quality_ok=bool(camera_quality_ok[i]),
                session_id=s_id
            ))
        return events
