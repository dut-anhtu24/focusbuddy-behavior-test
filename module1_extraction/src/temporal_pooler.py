"""
Temporal Max-Pooling (3:1) for Module 1.
Compresses 30 FPS stream to 10 FPS while strictly preserving micro-movement spikes (fidgeting, jerk)
by taking the argmax over extremity kinetic energy E_k in each 3-frame block.
"""

from typing import List, Optional, Tuple
import numpy as np
from .contracts import NormalizedFeatures


class TemporalPooler:
    """
    Buffers 3 frames @ 30 FPS and emits 1 representative frame @ 10 FPS with maximum E_k.
    """

    def __init__(self, block_size: int = 3):
        self.block_size = block_size
        self._buffer: List[Tuple[NormalizedFeatures, float]] = []
        self._emitted_count: int = 0

    def reset(self) -> None:
        """Reset internal buffer and counters."""
        self._buffer.clear()
        self._emitted_count = 0

    def push(
        self,
        feature: NormalizedFeatures,
        kinetic_energy: float
    ) -> Optional[NormalizedFeatures]:
        """
        Push a 30 FPS frame feature into buffer. If block is full (size 3),
        returns the argmax E_k sample and clears buffer. Otherwise returns None.
        """
        self._buffer.append((feature, kinetic_energy))

        if len(self._buffer) >= self.block_size:
            return self._emit_argmax()

        return None

    def flush(self) -> Optional[NormalizedFeatures]:
        """
        Emit argmax of any remaining frames in buffer when stream ends.
        """
        if not self._buffer:
            return None
        return self._emit_argmax()

    def _emit_argmax(self) -> NormalizedFeatures:
        """Find frame with maximum kinetic energy in buffer and return it."""
        # Find index with max kinetic energy
        max_idx = int(np.argmax([item[1] for item in self._buffer]))
        chosen_feature, _ = self._buffer[max_idx]
        self._buffer.clear()
        self._emitted_count += 1
        return chosen_feature

    @property
    def emitted_count(self) -> int:
        return self._emitted_count
