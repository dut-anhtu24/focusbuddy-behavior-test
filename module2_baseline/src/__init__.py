"""
Module 2: Personal Baseline Learning
"""

from .contracts import BaselineInputBatch, BaselineErrorOutput
from .dataset import SittingPoseDataset, MaskedStandardScaler, collate_baseline_batch, get_dataloaders
from .models import (
    StatisticalBaseline,
    LSTMAutoencoder,
    TransformerAutoencoder,
    CausalTCNPredictor,
    VariationalAutoencoder,
    masked_mse_loss,
    masked_feature_errors
)
from .trainer import Trainer, set_seed
from .evaluator import Module2Evaluator
from .improvements import (
    ContextAwareAutoencoder,
    QualityAwareLoss,
    RobustScoreCalibrator,
    StabilityVariableController
)

__all__ = [
    "BaselineInputBatch",
    "BaselineErrorOutput",
    "SittingPoseDataset",
    "MaskedStandardScaler",
    "collate_baseline_batch",
    "get_dataloaders",
    "StatisticalBaseline",
    "LSTMAutoencoder",
    "TransformerAutoencoder",
    "CausalTCNPredictor",
    "VariationalAutoencoder",
    "masked_mse_loss",
    "masked_feature_errors",
    "Trainer",
    "set_seed",
    "Module2Evaluator",
    "ContextAwareAutoencoder",
    "QualityAwareLoss",
    "RobustScoreCalibrator",
    "StabilityVariableController"
]
