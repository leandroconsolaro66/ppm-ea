"""
Verifier Types for PPM-EA Verifier Study.

Architecture: verifier is an OBSERVATION CHANNEL, not a performance modifier.
  true_steps   → what the agent actually did
  reported_steps → what the verifier says happened  (may differ from truth)

This separates:
  (A) agent structure  = patterns in true_steps
  (B) evaluation artifact = divergence between reported_steps and true_steps

Five verifier types with fundamentally different error models:

  high_reliability   — accurate but not perfect  (sens=0.95, spec=0.90)
  low_reliability    — mediocre accuracy          (sens=0.75, spec=0.70)
  human_sim          — structured biases: leniency + anchoring (autocorrelated errors)
  random_baseline    — ignores agent completely   (p=0.50 regardless)
  ensemble_3         — majority vote of 3 independent verifiers
"""

import numpy as np
from typing import List


class BaseVerifier:
    name = "base"

    def observe(self, true_steps: List[bool], rng: np.random.Generator) -> List[bool]:
        return list(true_steps)


class HighReliabilityVerifier(BaseVerifier):
    """High sensitivity and specificity — the 'ideal automated test suite'."""

    name = "high_reliability"

    def __init__(self, cfg: dict):
        self.sensitivity = cfg.get("sensitivity", 0.95)  # P(report+ | true+)
        self.specificity = cfg.get("specificity", 0.90)  # P(report- | true-)

    def observe(self, true_steps: List[bool], rng: np.random.Generator) -> List[bool]:
        return [
            bool(rng.random() < (self.sensitivity if s else 1.0 - self.specificity))
            for s in true_steps
        ]


class LowReliabilityVerifier(BaseVerifier):
    """Mediocre accuracy — noisy automated checker or weak oracle."""

    name = "low_reliability"

    def __init__(self, cfg: dict):
        self.sensitivity = cfg.get("sensitivity", 0.75)
        self.specificity = cfg.get("specificity", 0.70)

    def observe(self, true_steps: List[bool], rng: np.random.Generator) -> List[bool]:
        return [
            bool(rng.random() < (self.sensitivity if s else 1.0 - self.specificity))
            for s in true_steps
        ]


class HumanSimVerifier(BaseVerifier):
    """
    Structured human-like biases — NOT random noise.

    Three systematic effects:
    1. Leniency: base_specificity=0.72 → human judges miss ~28% of failures.
    2. Anchoring: previous reported outcome shifts current sensitivity.
       - After a reported success → slightly easier to see next success (anchor_boost).
       - After a reported failure → slightly harder to dismiss next failure (anchor_penalty).
    3. State-dependence: errors are AUTOCORRELATED, unlike iid random verifiers.
       This creates spurious run-length patterns in reported_steps.
    """

    name = "human_sim"

    def __init__(self, cfg: dict):
        self.base_sensitivity = cfg.get("base_sensitivity", 0.88)
        self.base_specificity = cfg.get("base_specificity", 0.72)
        self.anchor_boost   = cfg.get("anchor_boost", 0.06)
        self.anchor_penalty = cfg.get("anchor_penalty", 0.04)

    def observe(self, true_steps: List[bool], rng: np.random.Generator) -> List[bool]:
        reported = []
        prev = None  # previous reported outcome (anchoring state)

        for s in true_steps:
            sens = self.base_sensitivity
            spec = self.base_specificity

            if prev is True:
                # Saw success → slightly optimistic about the next step
                sens = min(sens + self.anchor_boost, 0.99)
                spec = max(spec - self.anchor_boost * 0.5, 0.01)
            elif prev is False:
                # Saw failure → slightly more stringent about the next step
                spec = min(spec + self.anchor_penalty, 0.99)
                sens = max(sens - self.anchor_penalty * 0.5, 0.01)

            p_report_true = sens if s else (1.0 - spec)
            r = bool(rng.random() < p_report_true)
            reported.append(r)
            prev = r

        return reported


class RandomBaselineVerifier(BaseVerifier):
    """
    Completely ignores agent performance — pure random baseline.

    Any structure in collapse scores produced by this verifier is 100% artifact:
    the verifier has zero information about what the agent actually did.
    This is the empirical lower bound for structure attribution.
    """

    name = "random_baseline"

    def __init__(self, cfg: dict):
        self.p = cfg.get("p", 0.50)

    def observe(self, true_steps: List[bool], rng: np.random.Generator) -> List[bool]:
        return [bool(rng.random() < self.p) for _ in true_steps]


class Ensemble3Verifier(BaseVerifier):
    """
    Majority vote of 3 independent verifiers with different accuracy levels.

    Members: high (0.95/0.90), medium (0.85/0.80), low (0.75/0.65).
    Majority vote cancels uncorrelated errors → net accuracy exceeds any single member.
    This approximates a committee-based evaluation or multi-pass testing.
    """

    name = "ensemble_3"

    def __init__(self, cfg: dict):
        self.members = cfg.get("members", [
            {"sensitivity": 0.95, "specificity": 0.90},
            {"sensitivity": 0.85, "specificity": 0.80},
            {"sensitivity": 0.75, "specificity": 0.65},
        ])

    def observe(self, true_steps: List[bool], rng: np.random.Generator) -> List[bool]:
        results = []
        for s in true_steps:
            votes = [
                rng.random() < (m["sensitivity"] if s else 1.0 - m["specificity"])
                for m in self.members
            ]
            results.append(sum(votes) > len(votes) / 2)
        return results


_REGISTRY = {
    "high_reliability": HighReliabilityVerifier,
    "low_reliability":  LowReliabilityVerifier,
    "human_sim":        HumanSimVerifier,
    "random_baseline":  RandomBaselineVerifier,
    "ensemble_3":       Ensemble3Verifier,
}


def create_verifier(verifier_type: str, verifier_configs: dict) -> BaseVerifier:
    """Instantiate a verifier by name using the config block."""
    cls = _REGISTRY.get(verifier_type)
    if cls is None:
        raise ValueError(f"Unknown verifier type: {verifier_type!r}. "
                         f"Available: {list(_REGISTRY)}")
    cfg = verifier_configs.get(verifier_type, {})
    return cls(cfg)
