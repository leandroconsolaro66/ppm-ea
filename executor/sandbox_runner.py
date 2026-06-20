"""
SandboxRunner: simulates multi-step agent task execution under controlled conditions.

Each task produces a binary sequence (success/failure per step).
Performance is modulated by three experimental factors and random ablation.

Factor effects:
  monitoring=high  → +monitoring_boost to base success probability
  verifier=high    → +verifier_boost   (low → -verifier_penalty)
  entropy=high     → wider Gaussian noise on success probability
  ablation (~30%)  → additional noise injection regardless of verifier setting
"""

import numpy as np
from typing import Dict, Any


class SandboxRunner:
    """Simulates task execution under a given experimental condition."""

    def __init__(self, config: dict, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.sim = config.get("simulation", {})
        self.n_steps = config.get("steps_per_task", 12)

    def run_task(
        self,
        monitoring: str,
        verifier: str,
        entropy: str,
        task_id: int,
        n_steps: int = None,
    ) -> Dict[str, Any]:
        """
        Simulate one task. Returns step sequence and metadata.

        Returns dict with: steps, success_rate, ablation_applied, effective_prob,
                           task_id, monitoring, verifier, entropy, n_steps
        """
        n = n_steps if n_steps is not None else self.n_steps

        base = self.sim.get("base_performance", 0.70)

        monitoring_delta = (
            self.sim.get("monitoring_boost", 0.12) if monitoring == "high" else 0.0
        )
        verifier_delta = (
            self.sim.get("verifier_boost", 0.15) if verifier == "high"
            else -self.sim.get("verifier_penalty", 0.10)
        )
        noise_std = (
            self.sim.get("entropy_noise_high", 0.12) if entropy == "high"
            else self.sim.get("entropy_noise_low", 0.03)
        )
        entropy_noise = float(self.rng.normal(0.0, noise_std))

        prob = float(np.clip(base + monitoring_delta + verifier_delta + entropy_noise, 0.05, 0.95))

        # Ablation: inject verifier noise in ~30% of tasks
        ablation_applied = False
        if self.rng.random() < self.sim.get("ablation_prob", 0.30):
            ablation_noise = float(self.rng.normal(0.0, self.sim.get("ablation_noise", 0.20)))
            prob = float(np.clip(prob + ablation_noise, 0.05, 0.95))
            ablation_applied = True

        steps = [bool(self.rng.random() < prob) for _ in range(n)]

        return {
            "task_id": task_id,
            "monitoring": monitoring,
            "verifier": verifier,
            "entropy": entropy,
            "steps": steps,
            "success_rate": float(np.mean(steps)),
            "ablation_applied": ablation_applied,
            "effective_prob": prob,
            "n_steps": n,
        }
