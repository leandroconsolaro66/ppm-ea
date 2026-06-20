"""
PPM: Persistent Performance Model

Maintains a rolling invariant vector across task executions.
Invariants = [success_rate, stability, recovery_rate, plateau_rate]
"""

import numpy as np
from typing import List, Optional


class PPM:
    """Tracks invariant state across sequential task executions."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.invariant_history: List[np.ndarray] = []
        self._current: Optional[np.ndarray] = None

    def update(self, steps: List[bool]) -> np.ndarray:
        """Compute invariants for a task's steps, append to history."""
        inv = self._compute(steps)
        self.invariant_history.append(inv)
        self._current = inv
        return inv

    def _compute(self, steps: List[bool]) -> np.ndarray:
        s = np.array(steps, dtype=float)
        n = len(s)

        success_rate = s.mean()

        # Stability: inverse of standard deviation
        stability = 1.0 - s.std()

        # Recovery rate: P(success_t | failure_{t-1})
        recoveries, failures_before = 0, 0
        for i in range(1, n):
            if not steps[i - 1]:
                failures_before += 1
                if steps[i]:
                    recoveries += 1
        recovery_rate = recoveries / max(failures_before, 1)

        # Plateau rate: proportion of 3-step windows with uniform outcome
        w = 3
        total_windows = max(n - w + 1, 1)
        plateaus = sum(
            1 for i in range(n - w + 1)
            if all(steps[i:i + w]) or not any(steps[i:i + w])
        )
        plateau_rate = plateaus / total_windows

        return np.array([success_rate, stability, recovery_rate, plateau_rate])

    @property
    def current(self) -> Optional[np.ndarray]:
        return self._current

    def get_history(self) -> List[np.ndarray]:
        return self.invariant_history

    def reset(self):
        self.invariant_history.clear()
        self._current = None
