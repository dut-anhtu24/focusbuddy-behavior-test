"""
Data contracts for Module 2 (Personal Baseline)
"""

from dataclasses import dataclass
from typing import Optional, List
import numpy as np
import torch


@dataclass
class BaselineInputBatch:
    """
    Contract 3.1: Input batch to Module 2.
    Shape:
        X: (B, T, F) float32, where T = 60, F = 16 (or 15 if stability excluded)
        mask: (B, T, F) float32 (1.0 = valid quality, 0.0 = occluded/low confidence)
    """
    X: torch.Tensor
    mask: torch.Tensor
    timestamps: Optional[torch.Tensor] = None
    session_ids: Optional[List[str]] = None


@dataclass
class BaselineErrorOutput:
    """
    Contract 3.2: Output of Module 2 per window or timestep, feeding into Module 3.
    """
    timestamp_sec: float
    raw_error: float
    normalized_error: float
    feature_contributions: np.ndarray  # Shape (F,)
    quality_flag: bool
