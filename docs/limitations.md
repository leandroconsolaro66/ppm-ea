# Limitations

This document consolidates the limitations of the PPM-EA study.
The same limitations are stated in Section 8 of the paper; they are reproduced here
for visibility and indexed for easy reference.

Readers should weight all findings in light of these constraints.

---

## L1 — Simulation Validity Gap

Experiments 1 and 2 contain no real LLM inference.
Success probabilities are drawn from parameterized Gaussian processes, not from actual
model outputs on actual tasks. The simulation captures the *logical structure* of
evaluation-agent interaction but not the complex, non-linear dynamics of real systems.

All Experiment 1 and 2 findings are properties of the simulation's parameterization.
They describe how the mathematical model behaves — not how real deployed agents behave.

The real-agent pilot (Section 6 of the paper) adds one directional data point:
N=72 step records on a single model (gemma4:latest, 27B) on arithmetic tasks.
This is too small for statistical inference and cannot be extrapolated.

---

## L2 — Design-Induced Effect Sizes

Verifier dominance in Experiment 1 (η²=0.395) follows directly from the chosen
parameter magnitudes: `verifier_boost=0.15 > monitoring_boost=0.12`.

A simulation with `monitoring_boost=0.25` and `verifier_boost=0.05` would produce
inverted results, with monitoring as the dominant factor.

There is no empirical prior anchoring these parameters to real-world values.
The parameter choices are illustrative, not calibrated.

---

## L3 — No Statistical Inference

All η² values are point estimates computed on N=160 (Experiment 1) and N=400 (Experiment 2).
No hypothesis tests, permutation tests, or confidence intervals were computed.

The values should be read as *within-simulation descriptive effect sizes*,
not as independently validated statistical quantities.

---

## L4 — Small Sample, High Variance

With 4 tasks per condition and 5 seeds, per-condition collapse estimates have wide
implicit uncertainty. Cross-seed mean collapse ranges from 0.184 to 0.264 for the
same factor combination (see Appendix C in the paper), illustrating this instability.

The PARTIAL\_STRUCTURE classification reflects this variance: the simulation produces
interpretable factor effects, but cross-seed regime stability falls short of
strong-structure thresholds at N=160.

---

## L5 — Binary Factors

All three factors (monitoring, verifier reliability, prompt entropy) are binary.
Real systems exist on continuous spectra with potential threshold effects and
non-linearities that a two-level design cannot detect.

---

## L6 — No Temporal Dependencies

Task success probabilities are drawn independently at each step.
Real agent trajectories exhibit path-dependence: prior failures affect context,
memory, and tool state. The drift metric captures surface variation in invariant
vectors but does not model the underlying dynamical system.

---

## L7 — Non-Stratified Ablation

The 30% noise ablation in Experiment 1 is applied uniformly across conditions,
not stratified by verifier level. The ablation effect estimate (Cohen's d proxy ≈ 0.40)
conflates verifier-level effects and cannot be cleanly interpreted as a standalone
ablation contribution.

---

## L8 — Anchoring Mechanism Underperforms

The `human_sim` verifier's anchoring model produces near-zero autocorrelation in
reported steps (r ≈ −0.02) — comparable to the `random_baseline` (r ≈ −0.10).

The structured, human-like temporal bias intended by the design is not detectable at
n=12 steps per task. Observing the expected autocorrelation signature would likely
require substantially longer task sequences.

---

## L9 — Real-Agent Pilot Scope

The pilot (Section 6) is a directional probe, not a validation:

- N=72 evaluated step records (3 seeds × 2 monitoring × 12 steps)
- Single model: gemma4:latest (27B parameters)
- Single domain: arithmetic (15 integer-answer problems)
- Temperature=0: reproducible but misses stochastic variance
- Format artifact is partially designed-in: `format_strict` is deliberately constructed
  to be biased toward the high-monitoring prompt format
- The 60 s timeout caused 14/15 high-monitoring responses to fail operationally,
  contaminating the high-monitoring condition with a resource artifact distinct from
  the format artifact we set out to measure

No claim is made beyond: "the format-rejection artifact is present in at least one
real LLM inference setting under the described conditions."

---

## Summary

| Limitation | Impact | Mitigation path |
|:--|:--|:--|
| Simulation only (L1) | Findings may not transfer to real agents | Run on SWE-bench / τ-bench |
| Design-induced effect sizes (L2) | η² values are not universal | Calibrate from real agent logs |
| No statistical inference (L3) | Cannot reject null hypotheses | Add permutation tests |
| Small N (L4) | High per-condition variance | More seeds, more tasks |
| Binary factors (L5) | Non-linearities missed | Continuous factor grid |
| No temporal dependencies (L6) | Drift signal is artificial | Autoregressive task model |
| Non-stratified ablation (L7) | Ablation effect is confounded | Stratify by condition |
| Anchoring not detectable (L8) | human\_sim anchoring not validated | Longer task sequences |
| Pilot scope (L9) | Single model, narrow domain | Multiple models, diverse tasks |
