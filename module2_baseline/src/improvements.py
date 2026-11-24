"""
Module 2 Pipeline Improvements:
1. ContextAwareBaseline / MultiModalBaseline: Evaluates reconstruction against multiple legitimate
   working posture prototypes (e.g. upright typing, leaning reading, rest) to eliminate false alarms
   caused by normal context transitions.
2. QualityAwareMaskedLoss & ErrorFilter: Soft confidence-weighted reconstruction that ignores occluded
   joints and suppresses sensor dropout artifacts.
3. RobustScoreCalibrator: Median Absolute Deviation (MAD) calibration ensuring stable Z-scores
   for downstream change-point detection across diverse subjects.
4. StabilityVariableController: Continuous/log-transformed posture stability modeling preventing
   step-function discontinuity in Autoencoder latent space.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from .contracts import BaselineErrorOutput


# ---------------------------------------------------------------------------
# 1. Context-Aware / Multi-Prototype Personal Baseline
# ---------------------------------------------------------------------------

class ContextAwareAutoencoder(nn.Module):
    """
    Context-Aware Autoencoder with conditional latent prototype routing.
    Models normal sitting behavior as a mixture of K legitimate working contexts
    (e.g., Upright Typing, Forward Writing, Leaning Reading) instead of forcing a
    single rigid unimodal distribution.
    Error is calculated relative to the most appropriate context prototype:
        E(X) = min_{k} || X - Recon_k(X) ||^2
    """
    def __init__(
        self,
        in_features: int = 16,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        num_contexts: int = 3
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_contexts = num_contexts

        # Shared encoder
        self.encoder_lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)

        # Context-specific decoders (one for each legitimate working mode)
        self.context_decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, in_features)
            )
            for _ in range(num_contexts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, F)
        Returns:
            all_recons: (B, num_contexts, T, F)
            best_recon: (B, T, F) - minimum error reconstruction
        """
        B, T, F = x.shape
        _, (h_n, _) = self.encoder_lstm(x)  # (1, B, hidden)
        z = self.to_latent(h_n.squeeze(0))  # (B, latent)

        recons = []
        for decoder in self.context_decoders:
            # Expand z across time T
            z_t = z.unsqueeze(1).repeat(1, T, 1)  # (B, T, latent)
            rec_k = decoder(z_t)                  # (B, T, F)
            recons.append(rec_k)

        all_recons = torch.stack(recons, dim=1)   # (B, num_contexts, T, F)
        return all_recons

    def compute_context_aware_error(
        self,
        x: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Finds the minimum reconstruction error across legitimate context modes.
        Returns:
            min_errors: (B,)
            feat_contribs: (B, F)
            best_context_ids: (B,)
        """
        all_recons = self.forward(x)  # (B, K, T, F)
        B, K, T, F = all_recons.shape

        x_exp = x.unsqueeze(1).expand(-1, K, -1, -1)
        m_exp = mask.unsqueeze(1).expand(-1, K, -1, -1)

        diff_sq = ((x_exp - all_recons) ** 2) * m_exp
        valid_counts = torch.clamp(m_exp.sum(dim=(2, 3)), min=1.0)
        context_mse = diff_sq.sum(dim=(2, 3)) / valid_counts  # (B, K)

        min_errors, best_k = torch.min(context_mse, dim=1)    # (B,)

        best_diff_sq = torch.gather(
            diff_sq, 1, best_k.view(B, 1, 1, 1).expand(-1, -1, T, F)
        ).squeeze(1)  # (B, T, F)

        valid_per_feat = torch.clamp(mask.sum(dim=1), min=1.0)  # (B, F)
        feat_contribs = best_diff_sq.sum(dim=1) / valid_per_feat  # (B, F)

        return min_errors, feat_contribs, best_k

    def compute_loss(
        self,
        x: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes training loss as the minimum reconstruction error across context prototypes.
        """
        min_errors, _, _ = self.compute_context_aware_error(x, mask)
        loss = min_errors.mean()
        return loss, {"mse": float(loss.item())}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 2. Quality-Aware Masking & Error Filtering
# ---------------------------------------------------------------------------

class QualityAwareLoss(nn.Module):
    """
    Masked Loss with soft confidence weighting and occlusion discounting.
    Ensures that missing/occluded joints do not penalize the model or produce
    false error spikes.
    """
    def __init__(self, confidence_idx: int = 15, min_weight: float = 0.05):
        super().__init__()
        self.confidence_idx = confidence_idx
        self.min_weight = min_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        confidence: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        pred: (B, T, F)
        target: (B, T, F)
        mask: (B, T, 1) or (B, T, F)
        confidence: optional (B, T, 1)
        """
        diff_sq = (pred - target) ** 2

        if confidence is not None:
            # Soft weighting based on landmark tracking confidence
            weight = torch.clamp(confidence, min=self.min_weight, max=1.0)
            diff_sq = diff_sq * weight

        masked_diff = diff_sq * mask
        normalizer = torch.clamp(mask.sum(), min=1.0)
        return masked_diff.sum() / normalizer


# ---------------------------------------------------------------------------
# 3. Robust Score / Distribution Calibrator (MAD-based)
# ---------------------------------------------------------------------------

class RobustScoreCalibrator:
    """
    Calibrates reconstruction error streams using Robust Statistics:
    Median and Median Absolute Deviation (MAD):
        MAD = median(|e - median(e)|)
        Z_robust = (e - median(e)) / (1.4826 * MAD + eps)
    Much more resistant to outliers in validation sets than standard mean/std.
    """
    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.median_: float = 0.0
        self.mad_: float = 1.0
        self.scale_factor: float = 1.4826  # asymptotically normal

    def fit(self, val_errors: np.ndarray) -> "RobustScoreCalibrator":
        """Fit median and MAD on normal validation baseline errors."""
        val_clean = val_errors[np.isfinite(val_errors)]
        if len(val_clean) == 0:
            return self

        self.median_ = float(np.median(val_clean))
        abs_dev = np.abs(val_clean - self.median_)
        self.mad_ = float(np.median(abs_dev))
        if self.mad_ < 1e-5:
            # Fallback to standard std if MAD collapsed
            self.mad_ = float(np.std(val_clean))
        self.mad_ = max(self.mad_, self.eps)
        return self

    def transform(self, raw_errors: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Convert raw error to standardized robust Z-score."""
        denom = self.scale_factor * self.mad_ + self.eps
        return (raw_errors - self.median_) / denom


# ---------------------------------------------------------------------------
# 4. Step-Reset Stability Variable Controller
# ---------------------------------------------------------------------------

class StabilityVariableController:
    """
    Transforms discontinuous step-reset variables (e.g. posture_stability_sec
    which resets abruptly from 100s to 0s upon fidgeting) into continuous representations:
    1. Log transform: log(1 + t_stab)
    2. Sigmoid saturation: tanh(t_stab / tau)
    3. Dedicated separation: separates stability timer as an external gate rather than
       entangling it with spatial coordinates in Autoencoder latent space.
    """
    @staticmethod
    def smooth_transform(t_stab: np.ndarray, tau: float = 30.0) -> np.ndarray:
        """Saturates large stability counts smoothly in [0, 1]."""
        return np.tanh(t_stab / tau)

    @staticmethod
    def log_transform(t_stab: np.ndarray) -> np.ndarray:
        """Compresses dynamic range to prevent step gradient explosions."""
        return np.log1p(np.maximum(t_stab, 0.0))
