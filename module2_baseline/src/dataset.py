"""
Dataset and DataLoader utilities for Sitting Behavior Windows.
Includes MaskedStandardScaler fitted strictly on training data.
"""

from typing import List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .contracts import BaselineInputBatch


class MaskedStandardScaler:
    """
    StandardScaler that computes mean and std strictly on timesteps with mask == 1.
    Prevents occluded or invalid frames from skewing normalization statistics.
    """
    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, mask: np.ndarray) -> "MaskedStandardScaler":
        """
        X: shape (N, T, F)
        mask: shape (N, T, F) or (N, T, 1)
        """
        if mask.ndim == 2:
            mask = mask[:, :, np.newaxis]
        if mask.shape[2] == 1 and X.shape[2] > 1:
            mask = np.repeat(mask, X.shape[2], axis=2)

        # Valid elements per feature
        valid_counts = np.sum(mask, axis=(0, 1))  # (F,)
        valid_counts = np.maximum(valid_counts, 1.0)

        masked_X = X * mask
        self.mean_ = np.sum(masked_X, axis=(0, 1)) / valid_counts  # (F,)

        # Variance calculation
        diff_sq = ((X - self.mean_) ** 2) * mask
        var = np.sum(diff_sq, axis=(0, 1)) / valid_counts
        std = np.sqrt(var)
        # Prevent division by zero for features with zero/near-zero variance in normal rhythm (e.g. presence_ratio)
        self.scale_ = np.maximum(std, 0.05).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        X: shape (N, T, F) or (T, F)
        """
        assert self.mean_ is not None and self.scale_ is not None, "Scaler not fitted!"
        return ((X - self.mean_) / self.scale_).astype(np.float32)

    def inverse_transform(self, X_norm: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None, "Scaler not fitted!"
        return (X_norm * self.scale_) + self.mean_


class SittingPoseDataset(Dataset):
    """
    PyTorch Dataset for sitting pose feature windows.
    Supports feature subselection (e.g. dropping feature 13: posture_stability_sec).
    """
    def __init__(
        self,
        X: np.ndarray,
        masks: np.ndarray,
        labels: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None,
        session_ids: Optional[List[str]] = None,
        feature_subset: Optional[List[int]] = None
    ):
        if feature_subset is not None:
            if masks.shape[-1] > 1:
                self.masks = masks[:, :, feature_subset].astype(np.float32)
            else:
                self.masks = masks.astype(np.float32)
            self.X = (X[:, :, feature_subset] * self.masks).astype(np.float32)
        else:
            self.masks = masks.astype(np.float32)
            self.X = (X * self.masks).astype(np.float32)

        self.labels = labels.astype(np.int64) if labels is not None else None
        self.timestamps = timestamps.astype(np.float32) if timestamps is not None else None
        self.session_ids = session_ids

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "X": torch.from_numpy(self.X[idx]),
            "mask": torch.from_numpy(self.masks[idx])
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.timestamps is not None:
            item["timestamp"] = torch.tensor(self.timestamps[idx], dtype=torch.float32)
        if self.session_ids is not None:
            item["session_id"] = self.session_ids[idx]
        return item


def collate_baseline_batch(batch: List[dict]) -> BaselineInputBatch:
    """
    Collates list of dicts into BaselineInputBatch contract.
    """
    X = torch.stack([b["X"] for b in batch], dim=0)
    mask = torch.stack([b["mask"] for b in batch], dim=0)
    timestamps = torch.stack([b["timestamp"] for b in batch], dim=0) if "timestamp" in batch[0] else None
    session_ids = [b["session_id"] for b in batch] if "session_id" in batch[0] else None
    return BaselineInputBatch(X=X, mask=mask, timestamps=timestamps, session_ids=session_ids)


def get_dataloaders(
    npz_path: str,
    batch_size: int = 64,
    feature_subset: Optional[List[int]] = None,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader, MaskedStandardScaler, np.ndarray]:
    """
    Loads dataset from NPZ file, fits MaskedStandardScaler strictly on train split,
    and returns (train_loader, val_loader, test_loader, scaler, feature_names).
    """
    data = np.load(npz_path, allow_pickle=True)
    X_train, M_train = data["X_train"], data["M_train"]
    X_val, M_val = data["X_val"], data["M_val"]
    X_test, M_test = data["X_test"], data["M_test"]
    y_test = data["y_test"]
    t_test = data["t_test"]
    s_test = list(data["s_test"])
    feature_names = data["feature_names"]

    if feature_subset is not None:
        feature_names = feature_names[feature_subset]

    # Fit scaler strictly on training data
    scaler = MaskedStandardScaler()
    X_tr_fit = X_train[:, :, feature_subset] if feature_subset is not None else X_train
    if feature_subset is not None and M_train.shape[-1] > 1:
        M_tr_fit = M_train[:, :, feature_subset]
    else:
        M_tr_fit = M_train
    scaler.fit(X_tr_fit, M_tr_fit)

    # Transform all splits
    if feature_subset is not None:
        X_tr_norm = scaler.transform(X_train[:, :, feature_subset])
        X_val_norm = scaler.transform(X_val[:, :, feature_subset])
        X_te_norm = scaler.transform(X_test[:, :, feature_subset])
        M_tr_sub = M_train[:, :, feature_subset] if M_train.shape[-1] > 1 else M_train
        M_val_sub = M_val[:, :, feature_subset] if M_val.shape[-1] > 1 else M_val
        M_te_sub = M_test[:, :, feature_subset] if M_test.shape[-1] > 1 else M_test
    else:
        X_tr_norm = scaler.transform(X_train)
        X_val_norm = scaler.transform(X_val)
        X_te_norm = scaler.transform(X_test)
        M_tr_sub = M_train
        M_val_sub = M_val
        M_te_sub = M_test

    train_ds = SittingPoseDataset(X_tr_norm, M_tr_sub)
    val_ds = SittingPoseDataset(X_val_norm, M_val_sub)
    test_ds = SittingPoseDataset(X_te_norm, M_te_sub, labels=y_test, timestamps=t_test, session_ids=s_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, scaler, feature_names
