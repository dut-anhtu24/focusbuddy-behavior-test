"""
Data contracts for Module 3: Change Point Detection
"""

from dataclasses import dataclass, field
from typing import List, Literal, Optional
import numpy as np


@dataclass
class ChangePointEvent:
    """
    Contract 3.3: Output event of Module 3 for downstream decision making (Modules 4 & 5).
    """
    triggered: bool
    timestamp_sec: float
    score: float
    direction: Literal["increase", "decrease", "shift"]
    duration_sec: float
    top_contributing_features: List[str] = field(default_factory=list)
    camera_quality_ok: bool = True
    session_id: Optional[str] = None
