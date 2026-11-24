"""
Module 3: Change Point & Anomaly Detection
"""

from .contracts import ChangePointEvent
from .detectors import (
    CUSUMDetector,
    EWMADetector,
    BOCPDDetector,
    IsolationForestDetector,
    OneClassSVMDetector
)
from .evaluator import Module3Evaluator
from .improvements import (
    PersistenceFilter,
    AdaptiveThresholdManager,
    ContributionAwareGate,
    AdaptiveCUSUMDetector,
    AdaptiveEWMADetector
)

__all__ = [
    "ChangePointEvent",
    "CUSUMDetector",
    "EWMADetector",
    "BOCPDDetector",
    "IsolationForestDetector",
    "OneClassSVMDetector",
    "Module3Evaluator",
    "PersistenceFilter",
    "AdaptiveThresholdManager",
    "ContributionAwareGate",
    "AdaptiveCUSUMDetector",
    "AdaptiveEWMADetector"
]
