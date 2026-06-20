"""
Verifier Analysis: metrics that separate agent structure from verifier-induced artifact.

Three core metrics:

  CVC  — Cross-Verifier Consistency
         For the same (M, E, seed, task), how much do verifier types agree on
         the apparent collapse score?
         High CVC → verifiers converge → structure is real
         Low CVC  → verifiers diverge  → structure depends on which verifier you chose

  VSI  — Verifier Sensitivity Index
         For each (M, E) condition, CV of mean apparent_collapse across verifier types.
         High VSI → measured collapse changes a lot depending on verifier choice
         Low VSI  → collapse estimate is verifier-robust

  CCS  — Corrected Collapse Score
         Collapse computed from true_steps (not reported_steps).
         This is the verifier-agnostic ground truth.
         CCS distribution vs. apparent_collapse distribution reveals total artifact load.

  Verifier Attribution
         Per verifier type: mean(apparent_collapse - true_collapse).
         Positive → verifier is pessimistic (inflates perceived collapse).
         Negative → verifier is optimistic/lenient (deflates perceived collapse).

RDIS Decomposition:
  Computing eta-squared separately on apparent_collapse and true_collapse reveals
  which factor effects are observation artifacts vs. true agent structure.
"""

import numpy as np
from itertools import combinations
from collections import defaultdict
from typing import Dict, List, Tuple


# ── Cross-Verifier Consistency (CVC) ─────────────────────────────────────────

def compute_cvc(records: List[Dict]) -> float:
    """
    CVC ∈ [0, 1].

    Groups records by (monitoring, entropy, seed, task_id) — the same agent execution
    seen through different verifier lenses. Measures agreement on apparent_collapse.

    Normalization: std is divided by 0.5 (maximum possible std for [0,1] values).
    CVC = 1 - mean_normalized_std.
    """
    groups: Dict = defaultdict(list)
    for rec in records:
        key = (rec["monitoring"], rec["entropy"], rec["seed"], rec["task_id"])
        groups[key].append(rec["apparent_collapse"])

    normalized_stds = []
    for collapses in groups.values():
        if len(collapses) > 1:
            normalized_stds.append(np.std(collapses) / 0.5)

    if not normalized_stds:
        return 1.0

    return float(np.clip(1.0 - np.mean(normalized_stds), 0.0, 1.0))


# ── Verifier Sensitivity Index (VSI) ─────────────────────────────────────────

def compute_vsi(records: List[Dict]) -> Dict:
    """
    VSI ∈ [0, ∞), typically [0, 1] for well-behaved distributions.

    Groups by (monitoring, entropy) → for each condition, compute the coefficient
    of variation (CV = std/mean) of per-verifier mean apparent collapse.

    Returns global VSI (mean CV across conditions) + per-condition breakdown.
    """
    # Accumulate per (condition, verifier_type)
    cond_verifier: Dict = defaultdict(lambda: defaultdict(list))
    for rec in records:
        key = (rec["monitoring"], rec["entropy"])
        cond_verifier[key][rec["verifier_type"]].append(rec["apparent_collapse"])

    per_condition = {}
    cvs = []

    for (m, e), vtype_data in cond_verifier.items():
        verifier_means = {vt: float(np.mean(v)) for vt, v in vtype_data.items()}
        means = list(verifier_means.values())

        if len(means) > 1 and np.mean(means) > 1e-9:
            cv = float(np.std(means) / np.mean(means))
        else:
            cv = 0.0

        cvs.append(cv)
        per_condition[f"M={m}_E={e}"] = {
            "cv": cv,
            "verifier_means": verifier_means,
            "range": float(max(means) - min(means)) if means else 0.0,
        }

    return {
        "global_vsi": float(np.mean(cvs)) if cvs else 0.0,
        "per_condition": per_condition,
    }


# ── Corrected Collapse Score summary ─────────────────────────────────────────

def compute_ccs_summary(records: List[Dict]) -> Dict:
    """
    Compare distributions of true_collapse vs. apparent_collapse.

    Returns means, stds, and the mean verifier_bias = mean(apparent - true).
    Positive bias → verifiers collectively over-report collapse (pessimistic).
    Negative bias → verifiers under-report collapse (optimistic).
    """
    true_c    = np.array([r["true_collapse"]     for r in records])
    apparent  = np.array([r["apparent_collapse"]  for r in records])
    bias      = np.array([r["verifier_bias"]      for r in records])

    return {
        "true_collapse_mean":     float(true_c.mean()),
        "true_collapse_std":      float(true_c.std()),
        "apparent_collapse_mean": float(apparent.mean()),
        "apparent_collapse_std":  float(apparent.std()),
        "mean_verifier_bias":     float(bias.mean()),
        "std_verifier_bias":      float(bias.std()),
        "abs_bias_mean":          float(np.abs(bias).mean()),
    }


# ── Per-verifier attribution ──────────────────────────────────────────────────

def compute_verifier_attribution(records: List[Dict]) -> Dict:
    """
    For each verifier type: mean and std of (apparent_collapse - true_collapse).

    This reveals the systematic reporting direction of each verifier:
      high_reliability  → small, unbiased errors
      low_reliability   → larger, somewhat biased errors
      human_sim         → leniency bias (negative mean bias on failures)
      random_baseline   → near-zero mean bias but huge variance
      ensemble_3        → smallest errors of all
    """
    per_type: Dict = defaultdict(list)
    for rec in records:
        per_type[rec["verifier_type"]].append(rec["verifier_bias"])

    return {
        vtype: {
            "mean_bias": float(np.mean(v)),
            "std_bias":  float(np.std(v)),
            "abs_mean":  float(np.mean(np.abs(v))),
            "n":         len(v),
        }
        for vtype, v in sorted(per_type.items())
    }


# ── RDIS on apparent vs. true collapse ───────────────────────────────────────

def compute_rdis_decomposed(records: List[Dict]) -> Dict:
    """
    Run the eta-squared decomposition separately on:
      1. apparent_collapse  — what an evaluator observes
      2. true_collapse      — ground truth agent performance

    Factors: monitoring, entropy, verifier_type.

    Key result:
      η²(verifier_type | apparent)  > 0  confirms observation bias
      η²(verifier_type | true)      ≈ 0  confirms verifier doesn't change agent behavior
    """
    apparent_rdis = _rdis_for_field(records, "apparent_collapse")
    true_rdis     = _rdis_for_field(records, "true_collapse")

    return {
        "apparent": apparent_rdis,
        "true":     true_rdis,
        "artifact_load": {
            factor: apparent_rdis.get(factor, 0.0) - true_rdis.get(factor, 0.0)
            for factor in apparent_rdis
        },
    }


def _rdis_for_field(records: List[Dict], field: str) -> Dict[str, float]:
    """Compute eta² for monitoring, entropy, verifier_type on `field`."""
    scores = np.array([r[field] for r in records])
    grand_mean = scores.mean()
    total_var = float(((scores - grand_mean) ** 2).sum())
    if total_var < 1e-12:
        return {}

    factors = ["monitoring", "entropy", "verifier_type"]
    result = {}

    for r in range(1, len(factors) + 1):
        for combo in combinations(factors, r):
            label = "x".join(combo)
            groups: Dict = {}
            for i, rec in enumerate(records):
                key = tuple(rec[f] for f in combo)
                groups.setdefault(key, []).append(scores[i])

            between_var = sum(
                len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups.values()
            )
            result[label] = float(np.clip(between_var / total_var, 0.0, 1.0))

    return result


# ── Phase diagrams (apparent vs. true) ───────────────────────────────────────

def compute_phase_diagrams(records: List[Dict]) -> Dict:
    """
    Phase diagrams for (M, E) conditions — one for apparent, one for true collapse.
    The divergence between the two visualizes factor-level artifact load.
    """
    apparent_phase: Dict = defaultdict(list)
    true_phase:     Dict = defaultdict(list)

    for rec in records:
        key = f"M={rec['monitoring']}_E={rec['entropy']}"
        apparent_phase[key].append(rec["apparent_collapse"])
        true_phase[key].append(rec["true_collapse"])

    return {
        "apparent": {k: float(np.mean(v)) for k, v in apparent_phase.items()},
        "true":     {k: float(np.mean(v)) for k, v in true_phase.items()},
        "divergence": {
            k: float(np.mean(apparent_phase[k])) - float(np.mean(true_phase[k]))
            for k in apparent_phase
        },
    }


# ── Cross-seed stability (on true collapse) ───────────────────────────────────

def compute_true_transition_stability(records: List[Dict]) -> float:
    """
    Transition stability computed on TRUE collapse regime labels.
    High score → same (M, E) condition produces same regime regardless of
    seed AND verifier choice, confirming agent-level structure.
    """
    combos: Dict = defaultdict(list)
    for rec in records:
        key = (rec["monitoring"], rec["entropy"])
        label = "stable" if rec["true_collapse"] < 0.25 else (
            "marginal" if rec["true_collapse"] < 0.50 else (
                "collapsing" if rec["true_collapse"] < 0.75 else "collapsed"
            )
        )
        combos[key].append(label)

    stabilities = []
    for labels in combos.values():
        mode = max(set(labels), key=labels.count)
        stabilities.append(labels.count(mode) / len(labels))

    return float(np.mean(stabilities)) if stabilities else 0.0


# ── Artifact fraction ─────────────────────────────────────────────────────────

def compute_artifact_fraction(records: List[Dict]) -> float:
    """
    Fraction of total apparent collapse variance that is NOT in true collapse.

    artifact_fraction = 1 - Var(true_collapse) / Var(apparent_collapse)

    Interpretable as: what fraction of observed variance is introduced by the verifier.
    If = 0.0 → verifier adds no noise (perfect).
    If = 1.0 → observed variance is entirely verifier artifact.
    """
    var_true     = float(np.var([r["true_collapse"]     for r in records]))
    var_apparent = float(np.var([r["apparent_collapse"]  for r in records]))

    if var_apparent < 1e-12:
        return 0.0

    return float(np.clip(1.0 - var_true / var_apparent, 0.0, 1.0))
