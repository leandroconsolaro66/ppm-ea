# Technical Methodology

This document describes the computational pipeline behind PPM-EA.
For full experimental context and discussion, see the paper (`paper/paper_camera_ready.pdf`).

---

## Overview

PPM-EA is a simulation framework. No real LLM inference occurs in Experiments 1 and 2.
Agent task success probabilities are generated from parameterized distributions, not from
actual model outputs. The framework studies the *logical structure* of evaluation-artifact
interactions, not the empirical dynamics of deployed models.

The external probe (Section 6 of the paper) is the only component that calls a real LLM.
It is a directional pilot, not a validation of the simulation's numerical results.

---

## Experimental Factors

Three binary factors define the experimental space:

| Factor | Symbol | Levels | Simulation effect |
|:--|:--|:--|:--|
| Monitoring intensity | M | `low`, `high` | +0.12 to `true_prob` when high |
| Verifier reliability | V | `high`, `low` | +0.15 / −0.10 to `true_prob` (Exp 1 only) |
| Prompt entropy | E | `low`, `high` | Gaussian noise σ=0.03 / σ=0.12 on `true_prob` |

In **Experiment 1**, verifier reliability feeds back into the agent's `true_prob`
(feedback quality model). In **Experiment 2**, verifier is restricted to an observation
channel: it cannot change what the agent does, only what we measure.

---

## True Probability Generation

```python
# Experiment 1 — verifier affects agent
true_prob = base_performance                   # 0.70
if monitoring == "high":   true_prob += 0.12
if verifier   == "high":   true_prob += 0.15
if verifier   == "low":    true_prob -= 0.10
noise = rng.normal(0, sigma)                   # sigma depends on entropy level
true_prob = clip(true_prob + noise, 0.05, 0.95)

# Experiment 2 — verifier is observer only
true_prob = base_performance                   # 0.60
if monitoring == "high":   true_prob += 0.20
noise = rng.normal(0, sigma)
true_prob = clip(true_prob + noise, 0.05, 0.95)
```

Steps are drawn as Bernoulli(true\_prob) for each of `steps_per_task=12` steps per task.

---

## Collapse Score

The primary outcome variable for each task execution:

```
C = 0.5 × (1 − success_rate) + 0.5 × sustained_low_rate
```

Where:
- `success_rate` = fraction of steps that succeeded
- `sustained_low_rate` = fraction of 3-step sliding windows with mean < θ (default θ=0.40)

Range: C ∈ [0, 1]. Regime labels:

| C range | Label |
|:--|:--|
| [0.00, 0.25) | stable |
| [0.25, 0.50) | marginal |
| [0.50, 0.75) | collapsing |
| [0.75, 1.00] | collapsed |

Implementation: `core/collapse.py → CollapseDetector.score()`

---

## Invariant Vector

Each task execution also produces a 4-dimensional state vector v ∈ [0, 1]⁴:

| Dimension | Symbol | Definition |
|:--|:--|:--|
| v₁ | success\_rate | mean(steps) |
| v₂ | stability | 1 − std(steps) |
| v₃ | recovery\_rate | P(success_t \| failure_{t-1}) |
| v₄ | plateau\_rate | fraction of 3-step windows with all-success or all-failure |

The **Persistent Performance Model** (PPM) tracks this vector across sequential task
executions within a seed. Drift is measured as cumulative L1 distance between
consecutive invariant vectors:

```
drift(t) = Σ_{i=1}^{t} ‖v_i − v_{i-1}‖₁
```

Implementation: `core/ppm.py → PPM`, `core/drift_monitor.py`

---

## RDIS — Relative Dominance of Interaction Structure

η² (eta-squared) measures the fraction of total collapse variance explained by each
factor or interaction. For a factor F:

```
η²(F) = SS_between(F) / SS_total
```

Where SS\_between(F) is the between-group sum of squares for factor F.

RDIS is the full table of η² values for all main effects and two-way/three-way interactions.
It is computed separately on `apparent_collapse` (what the verifier reports) and
`true_collapse` (CCS — verifier-agnostic ground truth). The difference between the two
tables reveals which factor effects are real vs. artifact.

Implementation: `analysis/regime_analysis.py → compute_rdis()`

---

## CVC — Cross-Verifier Consistency

For each (monitoring, entropy, seed, task) combination — the same agent behavior
observed through different verifier types:

```
CVC = 1 − mean_across_groups( std(apparent_collapse_across_verifiers) / 0.5 )
```

CVC ∈ [0, 1]. CVC=1 means all verifiers agree. CVC=0 means maximum disagreement.

Implementation: `analysis/verifier_analysis.py → compute_cvc()`

---

## VSI — Verifier Sensitivity Index

Coefficient of variation of mean apparent collapse across verifier types, computed
per (monitoring, entropy) condition:

```
VSI = std(mean_apparent_collapse_across_verifiers) / mean(mean_apparent_collapse_across_verifiers)
```

High VSI → the measured collapse level is sensitive to verifier choice.

Implementation: `analysis/verifier_analysis.py → compute_vsi()`

---

## CCS — Corrected Collapse Score

The collapse score computed from `true_steps` (Bernoulli draws from true\_prob,
before verifier observation). CCS is the verifier-agnostic ground truth.

```
bias_per_record = apparent_collapse − true_collapse
artifact_fraction = Var(bias) / Var(apparent_collapse)
```

Artifact fraction = 35.7% in the paper's Experiment 2 results, meaning 35.7% of
observed collapse variance is explained by verifier choice alone.

Implementation: `analysis/verifier_analysis.py → compute_ccs()`, `compute_artifact_fraction()`

---

## Verifier Types (Experiment 2)

Five verifier models, all applied as observation channels to the same true steps:

| Type | sens | spec | Error model |
|:--|:--:|:--:|:--|
| `high_reliability` | 0.95 | 0.90 | Accurate automated checker |
| `low_reliability` | 0.75 | 0.70 | Mediocre checker; systematic false positives/negatives |
| `human_sim` | 0.88 | 0.72 | Leniency bias; anchoring (autocorrelated errors) |
| `random_baseline` | 0.50 | 0.50 | Ignores agent; pure noise |
| `ensemble_3` | majority vote | — | Three members: high + medium + low |

`verifier.observe(true_step)` returns a reported step (bool).
In the observation-only model, this does not affect `true_prob` of subsequent steps.

Implementation: `executor/verifier_types.py`

---

## Real-Agent Pilot (External Probe)

The pilot tests whether the format-artifact mechanism operates in a real LLM.

**Setup:**
- Model: local Ollama LLM (temperature=0, deterministic)
- Tasks: 15 arithmetic problems with unambiguous integer answers
- Monitoring prompts:
  - *Low*: "Give only a single number as your answer." — no format instruction
  - *High*: chain-of-thought + explicit "Answer: \<number\>" format requirement
- Three verifiers applied post-hoc to the same cached responses:
  - `exact_match`: parses last number; ground-truth proxy
  - `format_strict`: only accepts "Answer: X" format with correct value
  - `lenient_check`: accepts correct number anywhere in response
- Seeds: 3 × 12-task orderings → N=72 evaluated step records

**Format artifact mechanism:** `format_strict` is biased toward high-monitoring responses
(which explicitly request "Answer: X" format). Low-monitoring correct responses lack the
format tag and are rejected entirely, inflating apparent collapse.

Implementation: `real_agent_pilot/run_real_pilot.py`, `real_agent_pilot/analysis_real_pilot.py`

---

## Structure Classification

After Experiment 1, regime stability is classified using two metrics:

- **Transition stability** = fraction of (regime_label, factor_condition) pairs that
  agree across all 5 seeds. Threshold for strong structure: ≥ 0.80.
- **Invariance** = 1 − mean\_std\_of\_invariant\_vector\_across\_seeds.
  Threshold: ≥ 0.70.

Current classification: **PARTIAL\_STRUCTURE** (stability=0.706, invariance=0.540).

Implementation: `analysis/regime_analysis.py → classify_regime_structure()`
