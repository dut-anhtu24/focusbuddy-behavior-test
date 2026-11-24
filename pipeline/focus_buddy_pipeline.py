"""
Master Orchestrator: FocusBuddy End-to-End Pipeline.
Seamlessly unifies:
- Module 1: Ingestion, BlazePose, Geometric Invariance, Micro-movement Kinematics, Temporal Max-Pooling (3:1 @ 10 Hz)
- Sliding Window Buffer: 60 timesteps (6.0 seconds @ 10 Hz)
- Module 2: Trained Baseline Model (LSTM-AE / Transformer-AE / Statistical) with Z-score Error Computation
- Module 3: Real-time Change Point Detection (CUSUM / EWMA) with Root Cause Attribution & Quality Gating
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import json
import time

import cv2
import numpy as np
import torch

from module1_extraction.src.contracts import FEATURE_NAMES_16D, NormalizedFeatures
from module1_extraction.src.extractor import FeatureExtractor
from module2_baseline.src.contracts import BaselineErrorOutput
from module2_baseline.src.models import (
    LSTMAutoencoder,
    TransformerAutoencoder,
    StatisticalBaseline,
    masked_feature_errors
)
from module3_changepoint.src.contracts import ChangePointEvent
from module3_changepoint.src.detectors import CUSUMDetector, EWMADetector

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PipelineResult:
    """Consolidated output per video frame."""
    frame_idx: int
    timestamp_sec: float
    sample_10hz: Optional[NormalizedFeatures] = None
    m2_output: Optional[BaselineErrorOutput] = None
    m3_event: Optional[ChangePointEvent] = None
    status: Literal[
        "INITIALIZING",
        "BUFFERING",
        "NORMAL_RHYTHM",
        "ANOMALY_ELEVATED",
        "CHANGE_POINT_TRIGGERED",
        "ABSENT"
    ] = "INITIALIZING"
    hud_frame: Optional[np.ndarray] = None


class FocusBuddyPipeline:
    """
    End-to-End Unified Pipeline for sitting behavior observation.
    Connects:
        Webcam / Video (30 FPS)
        -> Module 1 (16-D Feature Vector @ 10 Hz)
        -> Window Buffer (60 timesteps @ 10 Hz)
        -> Module 2 (Reconstruction Z-Score)
        -> Module 3 (Change Point Detection & Root Cause Attribution)
    """

    def __init__(
        self,
        model_type: Literal["lstm_ae", "transformer_ae", "statistical"] = "lstm_ae",
        detector_type: Literal["cusum", "ewma"] = "cusum",
        window_size: int = 60,
        stride: int = 1,
        device: Optional[str] = None,
        cusum_k: float = 0.5,
        cusum_h: float = 4.5,
        ewma_alpha: float = 0.1,
        ewma_l: float = 3.0,
        presence_threshold: float = 0.5,
        confidence_threshold: float = 0.4
    ):
        self.model_type = model_type
        self.detector_type = detector_type
        self.window_size = window_size
        self.stride = stride
        self.presence_threshold = presence_threshold
        self.confidence_threshold = confidence_threshold

        # Setup device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 1. Module 1: Feature Extractor
        self.module1 = FeatureExtractor(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1,
            pool_block_size=3
        )

        # 2. Sliding Window Buffer
        self.window_features = deque(maxlen=window_size)
        self.window_masks = deque(maxlen=window_size)
        self.window_times = deque(maxlen=window_size)

        # 3. Module 2: Load Model & Baseline Calibration
        self._init_module2(model_type)

        # 4. Module 3: Change Point Detector
        self._init_module3(detector_type, cusum_k, cusum_h, ewma_alpha, ewma_l)

        # State tracking
        self.frame_counter = 0
        self.last_m2_output: Optional[BaselineErrorOutput] = None
        self.last_m3_event: Optional[ChangePointEvent] = None
        self.event_history: List[Dict[str, Any]] = []

    def _init_module2(self, model_type: str) -> None:
        """Load trained Module 2 model, scaler, and calibration metrics."""
        self.val_mean = 0.0
        self.val_std = 1.0
        self.scaler_mean = np.zeros(16, dtype=np.float32)
        self.scaler_scale = np.ones(16, dtype=np.float32)

        # Load scaler if exists
        scaler_path = WORKSPACE_ROOT / "module2_baseline" / "outputs" / "scaler_16d.npz"
        if scaler_path.exists():
            sc_data = np.load(scaler_path)
            self.scaler_mean = sc_data["mean"]
            self.scaler_scale = np.maximum(sc_data["scale"], 0.05)

        # Load validation stats from metrics JSON
        metrics_path = WORKSPACE_ROOT / "module2_baseline" / "outputs" / "module2_metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics_list = json.load(f)
                for item in metrics_list:
                    name = item.get("model_name", "").lower()
                    if (model_type == "lstm_ae" and "lstm" in name) or \
                       (model_type == "transformer_ae" and "transformer" in name) or \
                       (model_type == "statistical" and "statistical" in name):
                        self.val_mean = float(item.get("val_mean", 0.0))
                        self.val_std = float(item.get("val_std", 1.0))
                        break

        # Instantiate model architecture
        if model_type == "lstm_ae":
            ckpt_path = WORKSPACE_ROOT / "module2_baseline" / "outputs" / "LSTM_AE_16D_best.pt"
            self.model = LSTMAutoencoder(
                in_features=16,
                hidden_dim=32,
                latent_dim=16,
                num_layers=1,
                bidirectional=False
            )
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device)
                self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device)
            self.model.eval()

        elif model_type == "transformer_ae":
            ckpt_path = WORKSPACE_ROOT / "module2_baseline" / "outputs" / "Transformer_AE_16D_best.pt"
            self.model = TransformerAutoencoder(
                in_features=16,
                d_model=32,
                nhead=4,
                num_layers=2,
                dim_feedforward=64
            )
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device)
                self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device)
            self.model.eval()

        elif model_type == "statistical":
            self.model = StatisticalBaseline(in_features=16)
            dataset_path = WORKSPACE_ROOT / "module2_baseline" / "data" / "behavior_dataset_16d.npz"
            if dataset_path.exists():
                d = np.load(dataset_path)
                self.model.fit(d["X_train"], d["M_train"])

        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

    def _init_module3(
        self,
        detector_type: str,
        cusum_k: float,
        cusum_h: float,
        ewma_alpha: float,
        ewma_l: float
    ) -> None:
        """Initialize Module 3 change-point detector."""
        if detector_type == "cusum":
            self.detector = CUSUMDetector(
                k=cusum_k,
                h=cusum_h,
                cooldown_steps=15,
                dt_sec=0.1
            )
        elif detector_type == "ewma":
            self.detector = EWMADetector(
                alpha=ewma_alpha,
                L=ewma_l,
                cooldown_steps=15,
                dt_sec=0.1
            )
        else:
            raise ValueError(f"Unsupported detector_type: {detector_type}")

    def reset(self) -> None:
        """Reset internal pipeline state."""
        self.module1.reset()
        self.window_features.clear()
        self.window_masks.clear()
        self.window_times.clear()
        self.detector.reset()
        self.frame_counter = 0
        self.last_m2_output = None
        self.last_m3_event = None
        self.event_history.clear()

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: Optional[float] = None,
        is_bgr: bool = True,
        render_hud: bool = True
    ) -> PipelineResult:
        """
        Process a single 30 FPS camera frame through the entire pipeline:
        Module 1 -> Window Buffer -> Module 2 -> Module 3.
        """
        if timestamp_sec is None:
            timestamp_sec = self.frame_counter * (1.0 / 30.0)
        self.frame_counter += 1

        # -------------------------------------------------------------
        # 1. Module 1: Ingestion, Pose & Temporal Max-Pooling (3:1 @ 10 Hz)
        # -------------------------------------------------------------
        sample_10hz = self.module1.process_frame(
            frame,
            timestamp_sec=timestamp_sec,
            is_bgr=is_bgr
        )

        status = "BUFFERING"

        # If this frame is not an argmax emission frame (emitted every 3 frames)
        if sample_10hz is None:
            hud = self._render_hud(frame, sample_10hz, self.last_m2_output, self.last_m3_event, status) if render_hud else None
            return PipelineResult(
                frame_idx=self.frame_counter - 1,
                timestamp_sec=timestamp_sec,
                sample_10hz=None,
                m2_output=self.last_m2_output,
                m3_event=self.last_m3_event,
                status="BUFFERING" if len(self.window_features) < self.window_size else "NORMAL_RHYTHM",
                hud_frame=hud
            )

        # -------------------------------------------------------------
        # 2. Sliding Window Buffer (60 timesteps @ 10 Hz)
        # -------------------------------------------------------------
        # Standardize features using training scaler
        scaled_vec = (sample_10hz.vector_16d - self.scaler_mean) / self.scaler_scale
        is_step_valid = 1.0 if sample_10hz.is_valid else 0.0

        self.window_features.append(scaled_vec)
        self.window_masks.append(np.array([is_step_valid], dtype=np.float32))
        self.window_times.append(timestamp_sec)

        # Check if buffer has reached full window (60 steps = 6.0 seconds)
        if len(self.window_features) < self.window_size:
            status = "BUFFERING"
            hud = self._render_hud(frame, sample_10hz, None, None, status) if render_hud else None
            return PipelineResult(
                frame_idx=self.frame_counter - 1,
                timestamp_sec=timestamp_sec,
                sample_10hz=sample_10hz,
                m2_output=None,
                m3_event=None,
                status=status,
                hud_frame=hud
            )

        # -------------------------------------------------------------
        # 3. Module 2: Reconstruction / Prediction Anomaly Inference
        # -------------------------------------------------------------
        X_win = np.array(self.window_features, dtype=np.float32)[np.newaxis, :, :]  # (1, 60, 16)
        M_win = np.array(self.window_masks, dtype=np.float32)[np.newaxis, :, :]     # (1, 60, 1)

        m2_output = self._infer_module2(X_win, M_win, timestamp_sec)
        self.last_m2_output = m2_output

        # Check user presence quality gate
        pres_ratio = sample_10hz.feature_dict.get("presence_ratio", 1.0)
        conf_score = sample_10hz.feature_dict.get("confidence_score", 1.0)
        quality_ok = bool(pres_ratio >= self.presence_threshold and conf_score >= self.confidence_threshold)

        if not quality_ok:
            status = "ABSENT"
        elif m2_output.normalized_error > 3.0:
            status = "ANOMALY_ELEVATED"
        else:
            status = "NORMAL_RHYTHM"

        # -------------------------------------------------------------
        # 4. Module 3: Change Point Detection & Attribution
        # -------------------------------------------------------------
        m3_event = self.detector.step(
            error_val=float(m2_output.normalized_error),
            timestamp_sec=timestamp_sec,
            feature_contrib=m2_output.feature_contributions,
            feature_names=FEATURE_NAMES_16D,
            camera_quality_ok=quality_ok
        )
        self.last_m3_event = m3_event

        if m3_event.triggered:
            status = "CHANGE_POINT_TRIGGERED"
            self.event_history.append({
                "timestamp_sec": float(m3_event.timestamp_sec),
                "score": float(m3_event.score),
                "direction": m3_event.direction,
                "top_features": m3_event.top_contributing_features,
                "normalized_error": float(m2_output.normalized_error)
            })

        hud = self._render_hud(frame, sample_10hz, m2_output, m3_event, status) if render_hud else None

        return PipelineResult(
            frame_idx=self.frame_counter - 1,
            timestamp_sec=timestamp_sec,
            sample_10hz=sample_10hz,
            m2_output=m2_output,
            m3_event=m3_event,
            status=status,
            hud_frame=hud
        )

    def process_16d(
        self,
        vector_16d: np.ndarray,
        timestamp_sec: float,
        is_valid: bool = True,
        feature_dict: Optional[Dict[str, float]] = None
    ) -> PipelineResult:
        """
        Directly process a 10 Hz 16-D feature vector through Module 2 and Module 3.
        Useful when streaming from pre-extracted datasets, edge sensor logs, or synthetic simulators.
        """
        self.frame_counter += 1

        if feature_dict is None:
            feature_dict = {name: float(vector_16d[i]) for i, name in enumerate(FEATURE_NAMES_16D)}

        sample_10hz = NormalizedFeatures(
            frame_idx=self.frame_counter - 1,
            timestamp_sec=timestamp_sec,
            vector_16d=vector_16d.astype(np.float32),
            is_valid=is_valid,
            feature_dict=feature_dict
        )

        # Standardize features using training scaler
        scaled_vec = (sample_10hz.vector_16d - self.scaler_mean) / self.scaler_scale
        is_step_valid = 1.0 if sample_10hz.is_valid else 0.0

        self.window_features.append(scaled_vec)
        self.window_masks.append(np.array([is_step_valid], dtype=np.float32))
        self.window_times.append(timestamp_sec)

        if len(self.window_features) < self.window_size:
            return PipelineResult(
                frame_idx=self.frame_counter - 1,
                timestamp_sec=timestamp_sec,
                sample_10hz=sample_10hz,
                m2_output=None,
                m3_event=None,
                status="BUFFERING"
            )

        # Module 2 inference
        X_win = np.array(self.window_features, dtype=np.float32)[np.newaxis, :, :]  # (1, 60, 16)
        M_win = np.array(self.window_masks, dtype=np.float32)[np.newaxis, :, :]     # (1, 60, 1)
        m2_output = self._infer_module2(X_win, M_win, timestamp_sec)
        self.last_m2_output = m2_output

        quality_ok = is_valid
        if not quality_ok:
            status = "ABSENT"
        elif m2_output.normalized_error > 3.0:
            status = "ANOMALY_ELEVATED"
        else:
            status = "NORMAL_RHYTHM"

        # Module 3 inference
        m3_event = self.detector.step(
            error_val=float(m2_output.normalized_error),
            timestamp_sec=timestamp_sec,
            feature_contrib=m2_output.feature_contributions,
            feature_names=FEATURE_NAMES_16D,
            camera_quality_ok=quality_ok
        )
        self.last_m3_event = m3_event

        if m3_event.triggered:
            status = "CHANGE_POINT_TRIGGERED"
            self.event_history.append({
                "timestamp_sec": float(m3_event.timestamp_sec),
                "score": float(m3_event.score),
                "direction": m3_event.direction,
                "top_features": m3_event.top_contributing_features,
                "normalized_error": float(m2_output.normalized_error)
            })

        return PipelineResult(
            frame_idx=self.frame_counter - 1,
            timestamp_sec=timestamp_sec,
            sample_10hz=sample_10hz,
            m2_output=m2_output,
            m3_event=m3_event,
            status=status
        )

    def _infer_module2(
        self,
        X_win: np.ndarray,
        M_win: np.ndarray,
        timestamp_sec: float
    ) -> BaselineErrorOutput:
        """Run inference on a single (1, 60, 16) window."""
        if self.model_type in ["lstm_ae", "transformer_ae"]:
            X_tensor = torch.from_numpy(X_win).to(self.device)
            M_tensor = torch.from_numpy(M_win).to(self.device)

            with torch.no_grad():
                recon = self.model(X_tensor)
                # Compute masked MSE
                diff_sq = ((X_tensor - recon) ** 2) * M_tensor
                valid_counts = torch.clamp(M_tensor.sum(dim=(1, 2)), min=1.0)
                raw_error = float((diff_sq.sum(dim=(1, 2)) / valid_counts).cpu().numpy()[0])

                # Per-feature error contributions
                valid_per_feat = torch.clamp(M_tensor.squeeze(-1).sum(dim=1), min=1.0)  # (1,)
                feat_err = (diff_sq.squeeze(0).sum(dim=0) / valid_per_feat).cpu().numpy()

        else:
            # StatisticalBaseline
            M_win_16 = np.repeat(M_win, 16, axis=-1)
            raw_errs, feat_contribs = self.model.predict_window_error(X_win, M_win_16)
            raw_error = float(raw_errs[0])
            feat_err = feat_contribs[0]

        # Standardize error to Z-score
        z_score = float((raw_error - self.val_mean) / max(self.val_std, 1e-6))

        return BaselineErrorOutput(
            timestamp_sec=timestamp_sec,
            raw_error=raw_error,
            normalized_error=z_score,
            feature_contributions=feat_err,
            quality_flag=True
        )

    def _render_hud(
        self,
        frame: np.ndarray,
        sample: Optional[NormalizedFeatures],
        m2_output: Optional[BaselineErrorOutput],
        m3_event: Optional[ChangePointEvent],
        status: str
    ) -> np.ndarray:
        """Render informative HUD overlay on the live video frame."""
        hud = frame.copy()
        h, w, _ = hud.shape

        # Top overlay banner
        overlay = hud.copy()
        cv2.rectangle(overlay, (0, 0), (w, 130), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.78, hud, 0.22, 0, hud)

        # Header Title
        cv2.putText(hud, f"FocusBuddy: Integrated Pipeline (M1 -> M2 -> M3)", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        # Status badge color
        status_colors = {
            "INITIALIZING": (150, 150, 150),
            "BUFFERING": (200, 150, 0),
            "NORMAL_RHYTHM": (0, 220, 0),
            "ANOMALY_ELEVATED": (0, 165, 255),
            "CHANGE_POINT_TRIGGERED": (0, 0, 255),
            "ABSENT": (120, 120, 240)
        }
        color = status_colors.get(status, (255, 255, 255))
        cv2.putText(hud, f"STATUS: {status}", (w - 320, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

        # Line 1: Kinematics & Posture
        if sample is not None:
            fd = sample.feature_dict
            ek = fd.get("kinetic_energy", 0.0)
            yaw = fd.get("yaw_ratio", 0.0)
            pitch = fd.get("pitch_drop", 0.0)
            stab = fd.get("posture_stability_sec", 0.0)
            pres = fd.get("presence_ratio", 0.0)

            line1 = f"M1: Ek={ek:.3f} | Yaw={yaw:+.2f} | Pitch={pitch:+.2f} | Stability={stab:.1f}s | Presence={pres*100:.0f}%"
            cv2.putText(hud, line1, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1)

        # Line 2: Module 2 Anomaly & Z-Score
        if m2_output is not None:
            z_err = m2_output.normalized_error
            line2 = f"M2 [{self.model_type.upper()}]: Raw Error={m2_output.raw_error:.4f} | Z-Score={z_err:+.2f} sigma"
            cv2.putText(hud, line2, (15, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 1)

        # Line 3: Module 3 Change Point Detection & Top Features
        if m3_event is not None:
            top_feats = ", ".join(m3_event.top_contributing_features[:3]) if m3_event.top_contributing_features else "None"
            line3 = f"M3 [{self.detector_type.upper()}]: Score={m3_event.score:.2f} | Root Causes: [{top_feats}]"
            cv2.putText(hud, line3, (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 230, 255), 1)
        elif status == "BUFFERING":
            buf_len = len(self.window_features)
            line3 = f"Buffering sliding window: {buf_len} / {self.window_size} frames (6.0s @ 10 Hz)..."
            cv2.putText(hud, line3, (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)

        # Alert banner if change point triggered
        if status == "CHANGE_POINT_TRIGGERED":
            alert_overlay = hud.copy()
            cv2.rectangle(alert_overlay, (0, h - 50), (w, h), (0, 0, 200), -1)
            cv2.addWeighted(alert_overlay, 0.85, hud, 0.15, 0, hud)
            cv2.putText(hud, ">>> ATTENTION: POSTURE CHANGE-POINT DETECTED! <<<", (w // 2 - 260, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

        return hud

    def process_video(
        self,
        video_path: str,
        output_video_path: Optional[str] = None,
        output_events_path: Optional[str] = None,
        max_frames: Optional[int] = None
    ) -> Dict[str, Any]:
        """Process an entire video file through the pipeline."""
        self.reset()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        t_start = time.time()
        frame_idx = 0
        all_results = []

        while True:
            ret, frame = cap.read()
            if not ret or (max_frames and frame_idx >= max_frames):
                break

            ts = frame_idx / fps
            res = self.process_frame(frame, timestamp_sec=ts, is_bgr=True, render_hud=True)
            all_results.append(res)

            if writer is not None and res.hud_frame is not None:
                writer.write(res.hud_frame)

            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()

        elapsed = time.time() - t_start

        # Export events
        if output_events_path:
            with open(output_events_path, "w", encoding="utf-8") as f:
                json.dump(self.event_history, f, indent=2)

        return {
            "total_frames": frame_idx,
            "elapsed_sec": elapsed,
            "fps": frame_idx / max(elapsed, 1e-4),
            "events_detected": len(self.event_history),
            "events": self.event_history
        }
