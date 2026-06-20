"""
ExtendedSandboxRunner: separates agent true performance from verifier observation.

Critical architectural difference from SandboxRunner:

  ORIGINAL: verifier affects true_prob (models verifier feedback quality)
            prob = base + monitoring + verifier_delta + entropy_noise
            → verifier changes what the agent achieves

  EXTENDED: verifier is an observation channel only (models verifier reporting accuracy)
            true_prob = base + monitoring + entropy_noise   (no verifier term)
            true_steps  = bernoulli(true_prob)              (agent ground truth)
            reported_steps = verifier.observe(true_steps)  (what we measure)
            → verifier changes what we SEE, not what the agent does

This separation enables:
  - true_collapse:     collapse computed from true_steps   (agent structure)
  - apparent_collapse: collapse computed from reported_steps (observed structure)
  - verifier_bias:     apparent_collapse - true_collapse   (verifier artifact)
"""

import numpy as np
from typing import Dict, Any, List

from executor.verifier_types import create_verifier
from core.collapse import CollapseDetector


class ExtendedSandboxRunner:
    """Simulates agent tasks with explicit separation of true vs. reported performance."""

    def __init__(self, config: dict, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.sim = config.get("simulation", {})
        self.n_steps = config.get("steps_per_task", 12)
        self.verifier_configs = config.get("verifiers", {})
        self._collapse = CollapseDetector(
            window=config.get("thresholds", {}).get("changepoint_window", 3),
            threshold=config.get("thresholds", {}).get("collapse_threshold", 0.40),
        )

    def run_task(
        self,
        monitoring: str,
        entropy: str,
        verifier_type: str,
        task_id: int,
        n_steps: int = None,
    ) -> Dict[str, Any]:
        """
        Simulate one task execution.

        Returns a dict containing both true and reported step sequences,
        plus pre-computed collapse scores for both.
        """
        n = n_steps if n_steps is not None else self.n_steps

        # ── True agent performance (verifier-free) ────────────────────
        base = self.sim.get("base_performance", 0.70)
        monitoring_delta = (
            self.sim.get("monitoring_boost", 0.12) if monitoring == "high" else 0.0
        )
        noise_std = (
            self.sim.get("entropy_noise_high", 0.12) if entropy == "high"
            else self.sim.get("entropy_noise_low", 0.03)
        )
        entropy_noise = float(self.rng.normal(0.0, noise_std))
        true_prob = float(np.clip(base + monitoring_delta + entropy_noise, 0.05, 0.95))

        true_steps: List[bool] = [
            bool(self.rng.random() < true_prob) for _ in range(n)
        ]

        # ── Verifier observation ──────────────────────────────────────
        verifier = create_verifier(verifier_type, self.verifier_configs)
        reported_steps: List[bool] = verifier.observe(true_steps, self.rng)

        # ── Pre-compute collapse scores ───────────────────────────────
        true_collapse     = self._collapse.score(true_steps)
        apparent_collapse = self._collapse.score(reported_steps)
        verifier_bias     = apparent_collapse - true_collapse

        return {
            "task_id":              task_id,
            "monitoring":           monitoring,
            "entropy":              entropy,
            "verifier_type":        verifier_type,
            "true_steps":           true_steps,
            "reported_steps":       reported_steps,
            "true_success_rate":    float(np.mean(true_steps)),
            "reported_success_rate": float(np.mean(reported_steps)),
            "true_prob":            true_prob,
            "true_collapse":        true_collapse,
            "apparent_collapse":    apparent_collapse,
            "verifier_bias":        verifier_bias,
            "n_steps":              n,
        }
