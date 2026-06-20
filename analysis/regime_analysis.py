"""
RegimeAnalysis: RDIS computation, transition stability, invariance scoring,
ablation sensitivity, and final structure classification.

RDIS (Regime Dominant Interaction Score):
  For every subset of {monitoring, verifier, entropy}, computes η² (eta-squared)
  — the proportion of total collapse variance explained by between-group differences.
  The interaction with the highest η² is the dominant interaction.
"""

import numpy as np
from itertools import combinations
from collections import defaultdict
from typing import Dict, List, Tuple


def compute_rdis(records: List[Dict]) -> Dict:
    """
    Identify the factor interaction that best explains collapse variance.

    Returns dominant interaction name, its score, all interaction scores,
    and total record count.
    """
    scores = np.array([r["collapse_score"] for r in records])
    grand_mean = scores.mean()
    total_var = float(((scores - grand_mean) ** 2).sum())

    factors = ["monitoring", "verifier", "entropy"]
    interaction_scores: Dict[str, float] = {}

    for r in range(1, len(factors) + 1):
        for combo in combinations(factors, r):
            label = "x".join(combo)
            groups = _group_scores(records, combo, scores)

            between_var = sum(
                len(g) * (np.mean(g) - grand_mean) ** 2
                for g in groups.values()
            )
            eta2 = between_var / max(total_var, 1e-9)
            interaction_scores[label] = float(np.clip(eta2, 0.0, 1.0))

    dominant = max(interaction_scores, key=interaction_scores.get)

    return {
        "dominant_interaction": dominant,
        "dominant_score": interaction_scores[dominant],
        "all_scores": interaction_scores,
        "total_records": len(records),
    }


def _group_scores(records: List[Dict], factors: Tuple, scores: np.ndarray) -> Dict:
    groups: Dict = {}
    for i, rec in enumerate(records):
        key = tuple(rec[f] for f in factors)
        groups.setdefault(key, []).append(scores[i])
    return groups


def compute_transition_stability(records: List[Dict]) -> float:
    """
    Fraction of seeds that agree on the same regime label for each factor combination.
    High score = reproducible regimes across seeds.
    """
    combos: Dict = defaultdict(list)
    for rec in records:
        key = (rec["monitoring"], rec["verifier"], rec["entropy"])
        combos[key].append(rec["regime_label"])

    stabilities = []
    for labels in combos.values():
        mode = max(set(labels), key=labels.count)
        stabilities.append(labels.count(mode) / len(labels))

    return float(np.mean(stabilities)) if stabilities else 0.0


def compute_invariance_score(all_histories: List[List[np.ndarray]]) -> float:
    """
    Cross-run consistency of final invariant vectors.
    Score = 1 - mean coefficient of variation across invariant dimensions.
    High score = same conditions produce similar invariant vectors.
    """
    finals = [h[-1] for h in all_histories if h]
    if len(finals) < 2:
        return 1.0

    arr = np.array(finals)
    means = arr.mean(axis=0)
    stds = arr.std(axis=0)
    cv = np.where(np.abs(means) > 1e-9, stds / (np.abs(means) + 1e-9), 0.0)
    return float(np.clip(1.0 - cv.mean(), 0.0, 1.0))


def compute_ablation_sensitivity(records: List[Dict]) -> float:
    """
    Cohen's d proxy: |mean_collapse_ablated - mean_collapse_clean| / pooled_std.
    Measures how much the verifier noise injection shifts collapse scores.
    """
    ablated = [r["collapse_score"] for r in records if r.get("ablation_applied")]
    clean = [r["collapse_score"] for r in records if not r.get("ablation_applied")]

    if not ablated or not clean:
        return 0.0

    mean_diff = abs(np.mean(ablated) - np.mean(clean))
    pooled_std = float(np.sqrt((np.std(ablated) ** 2 + np.std(clean) ** 2) / 2)) + 1e-9
    return float(mean_diff / pooled_std)


def classify_structure(
    invariance_score: float,
    rdis_score: float,
    transition_stability: float,
) -> str:
    """
    Final experiment classification based on three evidence signals.

    STRONG_STRUCTURE : all three signals are high → stable regimes confirmed
    PARTIAL_STRUCTURE: at least one signal is non-trivial → mixed evidence
    WEAK_OR_ARTIFACT : no signal exceeds noise → likely evaluation artifact
    """
    strong = (
        invariance_score > 0.65
        and rdis_score > 0.30
        and transition_stability > 0.70
    )
    partial = (
        invariance_score > 0.40
        or rdis_score > 0.15
        or transition_stability > 0.50
    )

    if strong:
        return "STRONG_STRUCTURE"
    if partial:
        return "PARTIAL_STRUCTURE"
    return "WEAK_OR_ARTIFACT"
