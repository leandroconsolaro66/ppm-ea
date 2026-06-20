"""
DriftMonitor: tracks cumulative drift of invariant vectors over time.

Drift per step = mean L1 distance between consecutive invariant vectors.
Cumulative drift = sum of all step drifts.
"""

import numpy as np
from typing import List


class DriftMonitor:
    """Accumulates invariant drift across a task sequence."""

    def __init__(self):
        self.drift_series: List[float] = []
        self.cumulative: float = 0.0

    def update(self, prev: np.ndarray, curr: np.ndarray) -> float:
        """Record one step of drift, return step value."""
        step = float(np.abs(curr - prev).mean())
        self.drift_series.append(step)
        self.cumulative += step
        return step

    def compute_from_history(self, history: List[np.ndarray]) -> float:
        """Compute total drift from a complete invariant history."""
        self.reset()
        for i in range(1, len(history)):
            self.update(history[i - 1], history[i])
        return self.cumulative

    def reset(self):
        self.drift_series.clear()
        self.cumulative = 0.0

    def summary(self) -> dict:
        if not self.drift_series:
            return {"cumulative": 0.0, "mean_step": 0.0, "max_step": 0.0}
        return {
            "cumulative": self.cumulative,
            "mean_step": float(np.mean(self.drift_series)),
            "max_step": float(np.max(self.drift_series)),
        }
