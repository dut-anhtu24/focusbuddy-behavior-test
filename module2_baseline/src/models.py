"""
Neural & Statistical Models for Module 2: Personal Baseline Learning.
Implements:
1. StatisticalBaseline (Mean / Covariance / Mahalanobis)
2. LSTMAutoencoder (LSTM-AE with Masked MSE)
3. TransformerAutoencoder (Lightweight Positional Transformer with Masked MSE)
4. CausalTCNPredictor (Dilated Causal 1D-CNN Autoregressive Predictor)
5. VariationalAutoencoder (Sequential VAE with Masked Reconstruction + KL Divergence)
"""

import math
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Masked Loss Functions
# ---------------------------------------------------------------------------

def masked_mse_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Computes Mean Squared Error strictly over valid mask elements.
    recon_x, x, mask: shape (B, T, F)
    """
    diff_sq = (recon_x - x) ** 2
    masked_diff = diff_sq * mask
    total_valid = torch.sum(mask) + eps
    return torch.sum(masked_diff) / total_valid


def masked_feature_errors(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Computes per-feature MSE over valid mask elements.
    Returns: shape (B, F)
    """
    diff_sq = (recon_x - x) ** 2 * mask  # (B, T, F)
    valid_per_feature = torch.sum(mask, dim=1) + eps  # (B, F)
    return torch.sum(diff_sq, dim=1) / valid_per_feature


# ---------------------------------------------------------------------------
# 1. Statistical Baseline
# ---------------------------------------------------------------------------

class StatisticalBaseline:
    """
    Non-deep learning statistical benchmark.
    Computes feature-wise mean and variance on normal baseline training data.
    Evaluates squared Mahalanobis / Z-score error on test sequences.
    """
    def __init__(self, in_features: int = 16, eps: float = 1e-6):
        self.in_features = in_features
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.cov_inv_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, mask: np.ndarray) -> "StatisticalBaseline":
        """
        Fits baseline mean and variance from masked training windows.
        X: (N, T, F)
        mask: (N, T, F)
        """
        valid_counts = np.maximum(np.sum(mask, axis=(0, 1)), 1.0)
        self.mean_ = np.sum(X * mask, axis=(0, 1)) / valid_counts  # (F,)
        diff_sq = ((X - self.mean_) ** 2) * mask
        var = np.sum(diff_sq, axis=(0, 1)) / valid_counts
        self.std_ = np.sqrt(var) + self.eps

        # Flatten valid timesteps for covariance calculation
        flat_x = X.reshape(-1, self.in_features)
        if mask.shape[-1] == self.in_features:
            flat_m = mask.reshape(-1, self.in_features)[:, 0]
        else:
            flat_m = mask.reshape(-1)
        valid_flat_x = flat_x[flat_m > 0.5]
        if len(valid_flat_x) > self.in_features:
            cov = np.cov(valid_flat_x, rowvar=False) + np.eye(self.in_features) * 1e-4
            self.cov_inv_ = np.linalg.pinv(cov)
        else:
            self.cov_inv_ = np.diag(1.0 / (var + 1e-4))
        return self

    def predict_window_error(self, X: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes raw window error and per-feature contributions.
        X: (B, T, F)
        mask: (B, T, F)
        Returns:
            raw_errors: (B,)
            feature_contribs: (B, F)
        """
        B, T, F = X.shape
        diff_sq = ((X - self.mean_) ** 2) * mask
        valid_per_feat = np.maximum(np.sum(mask, axis=1), 1e-8)  # (B, F)
        feat_errors = np.sum(diff_sq, axis=1) / valid_per_feat   # (B, F)
        raw_errors = np.mean(feat_errors, axis=1)                 # (B,)
        return raw_errors, feat_errors

    def count_parameters(self) -> int:
        return self.in_features * 2


# ---------------------------------------------------------------------------
# 2. LSTM Autoencoder
# ---------------------------------------------------------------------------

class LSTMAutoencoder(nn.Module):
    """
    Standard / Bidirectional LSTM Autoencoder with Masked MSE Loss.
    Encodes temporal dynamics into latent space and reconstructs original 16-D trajectory.
    """
    def __init__(
        self,
        in_features: int = 16,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        num_layers: int = 1,
        bidirectional: bool = False
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        num_dirs = 2 if bidirectional else 1

        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional
        )
        self.enc_to_latent = nn.Linear(hidden_dim * num_dirs, latent_dim)

        # Decoder
        self.latent_to_dec = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.out_proj = nn.Linear(hidden_dim, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, F)
        returns: (B, T, F) reconstructed
        """
        B, T, F = x.shape
        _, (h_n, _) = self.encoder_lstm(x)

        if self.bidirectional:
            # Concat forward and backward hidden states of top layer
            h_top = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            h_top = h_n[-1]

        latent = self.enc_to_latent(h_top)  # (B, latent_dim)

        # Expand latent representation across all T steps
        dec_init = self.latent_to_dec(latent).unsqueeze(1).repeat(1, T, 1)  # (B, T, hidden_dim)
        dec_out, _ = self.decoder_lstm(dec_init)
        recon_x = self.out_proj(dec_out)  # (B, T, F)
        return recon_x

    def compute_loss(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        recon_x = self.forward(x)
        loss = masked_mse_loss(recon_x, x, mask)
        return loss, recon_x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 3. Transformer Autoencoder
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 120):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        return x + self.pe[:, :x.size(1)]


class TransformerAutoencoder(nn.Module):
    """
    Lightweight Transformer Autoencoder.
    Positional Encoding + Multi-head Self-Attention layers + Linear projection.
    """
    def __init__(
        self,
        in_features: int = 16,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_features = in_features
        self.in_proj = nn.Linear(in_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=120)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, F)
        returns: (B, T, F)
        """
        h = self.in_proj(x)
        h = self.pos_encoder(h)
        enc_out = self.transformer_encoder(h)
        recon_x = self.out_proj(enc_out)
        return recon_x

    def compute_loss(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        recon_x = self.forward(x)
        loss = masked_mse_loss(recon_x, x, mask)
        return loss, recon_x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 4. Causal TCN Predictor
# ---------------------------------------------------------------------------

class CausalConv1dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(out_channels, out_channels, 1)
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        res = x if self.res_conv is None else self.res_conv(x)
        out = self.conv1(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]  # Chomp right side to enforce strict causality
        out = self.act(out)
        out = self.conv2(out)
        return self.act(out + res)


class CausalTCNPredictor(nn.Module):
    """
    Causal Temporal Convolutional Network.
    Predicts next timestep X_t from past timesteps X_{0..t-1}.
    Uses masked 1-step prediction error.
    """
    def __init__(
        self,
        in_features: int = 16,
        hidden_dim: int = 32,
        kernel_size: int = 3,
        dilations: Tuple[int, ...] = (1, 2, 4, 8)
    ):
        super().__init__()
        self.in_features = in_features
        blocks = []
        c_in = in_features
        for d in dilations:
            blocks.append(CausalConv1dBlock(c_in, hidden_dim, kernel_size, dilation=d))
            c_in = hidden_dim
        self.tcn = nn.Sequential(*blocks)
        self.out_proj = nn.Linear(hidden_dim, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, F)
        returns: (B, T, F) where output[:, t] predicts x[:, t+1] (or aligned prediction)
        """
        # Conv1d expects (B, F, T)
        x_perm = x.permute(0, 2, 1)
        feat = self.tcn(x_perm).permute(0, 2, 1)  # (B, T, hidden_dim)
        pred = self.out_proj(feat)                # (B, T, F)
        return pred

    def compute_loss(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict step t+1 from step t.
        Target: x[:, 1:, :], Prediction: pred[:, :-1, :]
        """
        pred = self.forward(x)
        # Shifted targets
        target = x[:, 1:, :]
        pred_shifted = pred[:, :-1, :]
        mask_shifted = mask[:, 1:, :]

        diff_sq = (pred_shifted - target) ** 2 * mask_shifted
        valid = torch.sum(mask_shifted) + 1e-8
        loss = torch.sum(diff_sq) / valid

        # Pad first step of pred to match original sequence length for metric evaluation
        pred_aligned = torch.cat([x[:, :1, :], pred_shifted], dim=1)
        return loss, pred_aligned

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 5. Sequential Variational Autoencoder (Seq-VAE)
# ---------------------------------------------------------------------------

class VariationalAutoencoder(nn.Module):
    """
    Sequential VAE (Seq-VAE).
    Encodes sequence into Gaussian posterior (mu, logvar), samples via reparameterization,
    and decodes back with Masked Reconstruction + beta * KL Divergence.
    """
    def __init__(
        self,
        in_features: int = 16,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        beta: float = 0.001
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.beta = beta

        # Encoder
        self.encoder_gru = nn.GRU(
            input_size=in_features,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.latent_to_dec = nn.Linear(latent_dim, hidden_dim)
        self.decoder_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.out_proj = nn.Linear(hidden_dim, in_features)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h_n = self.encoder_gru(x)
        h_last = h_n[-1]
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        B = z.size(0)
        dec_init = self.latent_to_dec(z).unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder_gru(dec_init)
        recon_x = self.out_proj(dec_out)
        return recon_x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, seq_len=x.size(1))
        return recon_x, mu, logvar

    def compute_loss(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        recon_x, mu, logvar = self.forward(x)
        recon_loss = masked_mse_loss(recon_x, x, mask)
        # Analytical KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1))
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
