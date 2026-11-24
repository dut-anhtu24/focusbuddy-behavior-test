"""
Stability Timer and Presence Ratio tracker for Module 1.
Tracks:
1. posture_stability_sec: Continuous sitting duration without micro-movements (Ek <= 0.15).
2. presence_ratio: Ratio of detected frames over a rolling window of 30 frames (1.0 sec @ 30 FPS).
"""

from collections import deque
from typing import Optional, Tuple


class StabilityPresenceTimer:
    """
    Maintains internal temporal state for user stability and presence.
    """

    def __init__(
        self,
        ek_threshold: float = 0.15,
        window_size_frames: int = 30,
        default_fps: float = 30.0
    ):
        self.ek_threshold = ek_threshold
        self.window_size_frames = window_size_frames
        self.default_fps = default_fps

        self.posture_stability_sec: float = 0.0
        self.presence_window: deque = deque(maxlen=window_size_frames)
        self.last_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Reset internal timers and sliding window."""
        self.posture_stability_sec = 0.0
        self.presence_window.clear()
        self.last_timestamp = None

    def update(
        self,
        is_detected: bool,
        kinetic_energy: float,
        timestamp_sec: float
    ) -> Tuple[float, float]:
        """
        Update stability timer and presence ratio.

        Args:
            is_detected: Whether human pose was successfully detected in this frame.
            kinetic_energy: Extremity kinetic energy Ek(t).
            timestamp_sec: Current frame timestamp in seconds.

        Returns:
            Tuple of (posture_stability_sec, presence_ratio)
        """
        # Determine delta_t
        if self.last_timestamp is not None and timestamp_sec > self.last_timestamp:
            delta_t = min(timestamp_sec - self.last_timestamp, 0.5)  # Guard against huge gaps
        else:
            delta_t = 1.0 / self.default_fps
        self.last_timestamp = timestamp_sec

        # Update presence window
        self.presence_window.append(1.0 if is_detected else 0.0)
        presence_ratio = float(sum(self.presence_window) / max(len(self.presence_window), 1))

        # Update posture stability timer
        # Reset if not detected, left chair, or kinetic energy exceeds fidget threshold
        if (not is_detected) or (kinetic_energy > self.ek_threshold):
            self.posture_stability_sec = 0.0
        else:
            self.posture_stability_sec += delta_t

        return float(self.posture_stability_sec), float(presence_ratio)
