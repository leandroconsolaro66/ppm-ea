"""
CollapseDetector: scores sustained performance drops and detects changepoints.

Collapse Score ∈ [0, 1]:
  0.5 × (1 - success_rate)          — failure magnitude
  0.5 × sustained_low_rate          — proportion of windows below threshold
"""

import numpy as np
from typing import List


class CollapseDetector:
    """Scores collapse for single tasks and detects changepoints in sequences."""

    def __init__(self, window: int = 3, threshold: float = 0.40):
        self.window = window
        self.threshold = threshold

    def score(self, steps: List[bool]) -> float:
        """Return collapse score ∈ [0, 1] for a single task's step sequence."""
        s = np.array(steps, dtype=float)
        n = len(s)
        success_rate = s.mean()

        # Fraction of sliding windows with mean below threshold
        if n < self.window:
            sustained = float(success_rate < self.threshold)
        else:
            total = n - self.window + 1
            bad = sum(
                1 for i in range(total)
                if s[i:i + self.window].mean() < self.threshold
            )
            sustained = bad / total

        return float(np.clip(0.5 * (1.0 - success_rate) + 0.5 * sustained, 0.0, 1.0))

    def detect_changepoints(self, series: List[float], delta: float = 0.30) -> List[int]:
        """
        Sliding-window changepoint detection.
        Returns indices where |mean_after - mean_before| > delta.
        """
        w = self.window
        n = len(series)
        cps = []
        for i in range(w, n - w + 1):
            before = np.mean(series[max(0, i - w):i])
            after = np.mean(series[i:min(n, i + w)])
            if abs(after - before) > delta:
                cps.append(i)
        return cps

    @staticmethod
    def regime_label(collapse: float) -> str:
        """Map collapse score to a human-readable regime label."""
        if collapse < 0.25:
            return "stable"
        elif collapse < 0.50:
            return "marginal"
        elif collapse < 0.75:
            return "collapsing"
        return "collapsed"
