# Persistent Performance Models for Failure Regime Analysis in Simulated LLM Agents: A Controlled Ablation Study

**Anonymous Authors**  
*NeurIPS Workshop on Evaluating Evaluations of Language Models (EELM), 2026*

---

## Abstract

We introduce PPM-EA (Persistent Performance Model – Execution Anchored Drift Analysis), a simulation framework for studying whether stable failure regimes emerge in agents operating under closed-loop feedback. We operationalize three experimental factors — monitoring intensity, verifier reliability, and prompt entropy — and measure collapse score, invariant drift, and cross-seed regime stability across a factorial grid of 40 conditions spanning 160 task executions. Our primary finding is *partial structure*: verifier reliability is the dominant single factor (η² = 0.395), with a three-way interaction (monitoring × verifier × entropy, η² = 0.472) explaining the largest fraction of collapse variance. However, cross-seed transition stability reaches only 0.706 and invariance only 0.540, precluding a strong claim of regime robustness. A verifier noise ablation (applied to 40% of executed tasks) produces a small but detectable effect on collapse scores (Cohen's d proxy = 0.40). We interpret these findings as partial evidence that evaluation scaffolding — specifically the verifier — creates structured performance trajectories that are real within the simulation but whose generalizability to actual LLM deployment remains unconfirmed. All code and results are released in the accompanying repository.

---

## 1. Introduction

The evaluation of large language model (LLM) agents presents a methodological tension that the field has not yet resolved: the signal used to assess an agent's quality is produced by the same evaluation loop the agent operates within. When a verifier decides whether a step succeeded, and that decision feeds back into the agent's next action, performance measurements become entangled with the evaluation scaffold's own reliability. This entanglement is particularly acute in long-horizon agent settings, where multi-step tasks require sequential verification and small verifier errors compound across a full trajectory.

Two positions exist in the current literature. The first holds that structured evaluation scaffolds reveal genuine behavioral modes — that agents collapse into identifiable failure regimes when certain conditions (poor monitoring, unreliable verification, high-entropy prompting) co-occur. The second holds that observed performance patterns are largely *evaluation-induced artifacts*: the structure belongs to the measurement apparatus, not to the agent being measured.

Distinguishing these positions requires controlled experiments with systematically varied evaluation conditions. Existing benchmarks such as SWE-bench [CITATION], τ-bench [CITATION], and tool-use evaluations in multi-agent frameworks such as LangGraph [CITATION] and AutoGen [CITATION] were designed primarily to rank agents rather than to characterize the stability properties of evaluation itself. We address this gap with a targeted simulation framework.

**Research question.** *Do stable failure regimes exist in agents under closed-loop feedback, or are observed performance patterns artifacts of the evaluation procedure?*

**Contributions:**
1. We define a minimal experimental framework (PPM-EA) for probing this question with controlled factor variation.
2. We execute a full factorial experiment across three binary factors (2³ = 8 regimes) with five random seeds, producing 160 labeled task records.
3. We report quantitative evidence for *partial structure*: verifier reliability dominates collapse variance, but cross-seed consistency falls short of strong-regime classification.
4. We identify and measure an *evaluation anchoring* effect: the three-way interaction (monitoring × verifier × entropy) explains marginally more variance than verifier alone, suggesting that monitoring provides a partial buffer against verifier unreliability.

We explicitly do not claim that these results characterize real LLM agents. The simulation was designed to make specific hypotheses testable and interpretable; its findings are propositions about the simulation's dynamics, not empirical discoveries about deployed models.

---

## 2. Related Work

**Agent evaluation benchmarks.** SWE-bench [CITATION] and its variants evaluate code agents on GitHub issues, using automated test suites as verifiers. τ-bench [CITATION] extends this to tool-use tasks in retail and airline domains. Both frameworks treat verifier correctness as a given and focus on agent capability; neither examines how verifier reliability interacts with performance measurement. Our work treats verifier reliability as an independent variable rather than a fixed assumption.

**Multi-agent orchestration.** LangGraph [CITATION] and AutoGen [CITATION] provide infrastructure for multi-step agent execution with human-in-the-loop and automated checking. Their evaluation components are typically static; the dynamic relationship between monitoring intensity and agent failure under varying verifier conditions has not been characterized systematically.

**Evaluation reliability and bias.** Prior work on LLM-as-judge [CITATION] has documented systematic biases (position bias, verbosity preference) in automated evaluators. Rabinovich et al. [CITATION] show that evaluation consistency degrades under prompt paraphrase. Xu et al. [CITATION] note that benchmark contamination inflates apparent capabilities. These findings motivate studying verifier reliability as a structural variable.

**Failure mode characterization.** Shen et al. [CITATION] identify categories of agent failure (planning errors, tool misuse, loop behavior) in long-horizon tasks, but do not model these as persistent regimes tied to evaluation conditions. Our collapse score and regime taxonomy offer one formalization of this direction.

**Drift and distributional shift.** In the reinforcement learning literature, policy drift [CITATION] and reward hacking [CITATION] describe behavioral instability under optimization. PPM-EA borrows the notion of invariant tracking from these areas and applies it to supervised evaluation rather than optimized behavior.

---

## 3. Method

### 3.1 Experimental Factors

We define three binary factors representing evaluable dimensions of an agent's operating environment:

- **Monitoring intensity** (`M ∈ {low, high}`): degree to which execution state is observed and fed back. High monitoring adds a +0.12 offset to the task success probability in the simulation.
- **Verifier reliability** (`V ∈ {high, low}`): accuracy of the correctness signal returned to the agent. High reliability adds +0.15; low reliability subtracts −0.10 from success probability.
- **Prompt entropy** (`E ∈ {low, high}`): variability of task specification. Operationalized as the standard deviation of Gaussian noise on success probability: σ = 0.12 (high) or σ = 0.03 (low).

The interaction of these three factors across five seeds (42–46) produces 40 unique conditions, each executed with 4 sequential tasks of 12 steps each, yielding 160 records and 1,920 individual step observations.

### 3.2 Persistent Performance Model (PPM)

For each task execution, we compute a four-dimensional *invariant vector* **v** ∈ [0, 1]⁴:

| Dimension | Symbol | Definition |
|---|---|---|
| Success rate | v₁ | Mean step success across 12 steps |
| Stability | v₂ | 1 − σ(steps), inverse of step variance |
| Recovery rate | v₃ | P(successₜ | failureₜ₋₁) |
| Plateau rate | v₄ | Fraction of 3-step windows with uniform outcome |

The PPM maintains a rolling history of invariant vectors across the 4 tasks of a condition. The vector at task t represents the *cumulative behavioral state* at that point in the sequence.

### 3.3 Collapse Score

The collapse score *C* ∈ [0, 1] for a single task is:

> **C = 0.5 × (1 − v₁) + 0.5 × s**

where *s* is the fraction of non-overlapping 3-step windows in which mean step success falls below threshold θ = 0.40. This combines *failure magnitude* (the v₁ component) with *failure persistence* (the sliding-window component), following the intuition that an agent that is occasionally wrong differs qualitatively from one that is persistently failing.

### 3.4 Invariant Drift

Step drift dₜ is the mean L1 distance between consecutive invariant vectors:

> **dₜ = (1/4) × ||vₜ − vₜ₋₁||₁**

Cumulative drift Dₙ = Σ dₜ measures the total behavioral displacement across a condition's task sequence.

### 3.5 Regime Dominant Interaction Score (RDIS)

For each subset F ⊆ {M, V, E}, we compute a between-group variance decomposition:

> **η²(F) = SS_between(F) / SS_total**

where SS_between is the sum of squared deviations of group means from the grand mean, weighted by group size, and SS_total is the total sum of squares of collapse scores across all 160 records. η² is our RDIS proxy; the factor subset achieving maximum η² is the *dominant interaction*.

**Note on statistical significance.** The η² values reported here are effect-size estimates, not hypothesis test outputs. No p-values or bootstrap confidence intervals were computed. The small N (160 records) and deterministic simulation structure prevent interpretation as independently replicated empirical findings. All η² values should be read as *within-simulation effect sizes*.

### 3.6 Changepoint Detection

For each condition's 4-task collapse sequence, we apply a sliding-window changepoint test: index i is flagged if |mean(C[i−w:i]) − mean(C[i:i+w])| > δ, with window w = 3 and δ = 0.30. This detects abrupt regime transitions within conditions. We apply the same procedure globally across the 160-record sequence as an exploratory check.

### 3.7 Ablation: Verifier Noise Injection

In approximately 30% of tasks (realized: 64/160 = 40.0%), we inject an additional Gaussian perturbation N(0, 0.20) on top of the computed success probability. This operationalizes the hypothesis that verifier unreliability is partially stochastic (e.g., model-as-judge inconsistency). The ablation condition is sampled independently per task using the condition-specific random seed, so it is not uniform across the grid.

---

## 4. Experiments

### 4.1 Setup

All experiments were executed in a pure Python simulation requiring only `numpy` (≥1.24) and `pyyaml`. No neural network inference was performed; the simulation models agent behavior via parameterized success probabilities rather than actual LLM calls. This is both a limitation (see Section 8) and an epistemic choice: we prioritize controlled reproducibility over ecological validity in this initial study.

The full factorial grid comprises 2³ = 8 factor combinations × 5 seeds = 40 conditions × 4 tasks = 160 task records. Total wall time was 0.036 seconds on a single CPU core.

### 4.2 Global Summary Statistics

| Metric | Value |
|---|---|
| Total records | 160 |
| Global mean collapse score | 0.2148 |
| Global mean step drift | 0.1407 |
| Invariance score (cross-run) | 0.5399 |
| Transition stability | 0.7063 |
| RDIS (dominant, η²) | 0.4724 |
| Dominant interaction | M × V × E |
| Classification | PARTIAL_STRUCTURE |

### 4.3 Regime Distribution

Applying the regime taxonomy to individual task records yields:

| Regime | Count | Fraction |
|---|---|---|
| Stable (C < 0.25) | 101 | 63.1% |
| Marginal (0.25 ≤ C < 0.50) | 41 | 25.6% |
| Collapsing (0.50 ≤ C < 0.75) | 13 | 8.1% |
| Collapsed (C ≥ 0.75) | 5 | 3.1% |

The majority of tasks fall in the *stable* regime, reflecting the simulation's base success probability of 0.70. The right tail (collapsing + collapsed) accounts for 11.2% of records and arises predominantly from conditions with `V=low`.

---

## 5. Results

### 5.1 Factor Main Effects (η²)

| Factor | η² | Mean collapse (low level) | Mean collapse (high level) |
|---|---|---|---|
| Verifier (V) | **0.3950** | high: 0.0795 ± 0.090 | low: 0.3501 ± 0.219 |
| Monitoring (M) | 0.0595 | low: 0.2673 ± 0.233 | high: 0.1623 ± 0.181 |
| Entropy (E) | 0.0047 | low: 0.2001 ± 0.202 | high: 0.2295 ± 0.227 |

**Verifier reliability is the dominant single factor** (η² = 0.395), explaining approximately 39.5% of total collapse variance. The gap between high-verifier (mean C = 0.080) and low-verifier (mean C = 0.350) conditions is the largest effect in the experiment. Monitoring shows a moderate effect (η² = 0.060): high monitoring reduces mean collapse from 0.267 to 0.162. Prompt entropy has a negligible main effect (η² = 0.005); the difference between low- and high-entropy conditions (0.200 vs. 0.230) falls within the standard deviation range.

### 5.2 Interaction Effects

| Interaction | η² |
|---|---|
| M × V × E (three-way) | **0.4724** |
| M × V | 0.4674 |
| V × E | 0.3998 |
| M × E | 0.0644 |
| V (main) | 0.3950 |
| M (main) | 0.0595 |
| E (main) | 0.0047 |

The three-way interaction achieves the highest η² (0.472), marginally exceeding the M × V two-way interaction (0.467). The near-equality of these two values indicates that entropy contributes minimally beyond the M × V term — consistent with the negligible entropy main effect. The V × E interaction (η² = 0.400) closely tracks the verifier main effect, suggesting that entropy modulates verifier effects only weakly.

**The M × V synergy.** Conditioning on verifier level:

| V | M | Mean C | Std C | n |
|---|---|---|---|---|
| high | high | 0.0515 | 0.066 | 40 |
| high | low | 0.1075 | 0.101 | 40 |
| low | high | 0.2731 | 0.192 | 40 |
| low | low | 0.4271 | 0.218 | 40 |

These results reveal an *asymmetric buffering* pattern: when the verifier is reliable (V=high), monitoring has limited additional benefit (M differentiates 0.052 vs. 0.108, Δ = 0.056). When the verifier is unreliable (V=low), monitoring provides a meaningful buffer (0.273 vs. 0.427, Δ = 0.154). This interaction — monitoring as a partial verifier substitute — is the clearest structural finding of this study.

### 5.3 Phase Diagram

All 8 regimes ordered by mean collapse:

| Regime | Mean C | Std C | Label |
|---|---|---|---|
| M=high, V=high, E=low | 0.043 | 0.051 | Stable |
| M=high, V=high, E=high | 0.060 | 0.077 | Stable |
| M=low, V=high, E=low | 0.093 | 0.085 | Stable |
| M=low, V=high, E=high | 0.122 | 0.113 | Stable |
| M=high, V=low, E=low | 0.260 | 0.166 | Marginal |
| M=high, V=low, E=high | 0.287 | 0.214 | Marginal |
| M=low, V=low, E=low | 0.406 | 0.208 | Collapsing |
| M=low, V=low, E=high | 0.448 | 0.224 | Collapsing |

The four stable regimes all share V=high; the four marginal-to-collapsing regimes all share V=low. This clean partition along the verifier axis reinforces the η² finding. Within each verifier level, monitoring provides monotone separation. Entropy produces consistent but small upward shifts within each (M, V) pair.

The coefficient of variation (CV = std/mean) is notably higher for high-verifier conditions (CV ≈ 0.9–1.3) than for low-verifier conditions (CV ≈ 0.5–0.7), suggesting that the *within-regime variance* is itself factor-dependent: reliable verifier conditions produce more heterogeneous outcomes across seeds (some tasks are fully stable, some are marginal), while unreliable verifier conditions concentrate outcomes in a persistently poor range.

### 5.4 Cross-Seed Stability

Per-seed global mean collapse scores:

| Seed | Mean C | Std C |
|---|---|---|
| 42 | 0.184 | 0.202 |
| 43 | 0.205 | 0.173 |
| 44 | 0.197 | 0.167 |
| 45 | 0.264 | 0.249 |
| 46 | 0.224 | 0.260 |

Seeds 42–44 cluster tightly (range: 0.184–0.205); seeds 45–46 are elevated and show higher within-seed variance. This spread contributes to the moderate transition stability score (0.706): the same factor combination does not always map to the same regime label across seeds, particularly in the V=high conditions where the simulation's base performance is close to regime boundaries.

The invariance score of 0.540 reflects this: across all runs, the final invariant vectors show moderate cross-run consistency (1 − mean coefficient of variation across 4 dimensions), but far from the ≥0.65 threshold that would qualify as strong-structure evidence.

### 5.5 Invariant Vector Comparison

Mean invariant vectors averaged by verifier level:

| Verifier | v₁ (success) | v₂ (stability) | v₃ (recovery) | v₄ (plateau) |
|---|---|---|---|---|
| high | 0.876 | 0.733 | 0.726 | 0.691 |
| low | 0.614 | 0.562 | 0.675 | 0.321 |

The most pronounced separation occurs in v₁ (success rate: Δ = 0.262) and v₄ (plateau rate: Δ = 0.370). The plateau rate difference is notable: high-verifier conditions produce sequences with substantially more persistent success windows (v₄ = 0.691), while low-verifier conditions show fewer extended uniform windows (v₄ = 0.321) — consistent with the interpretive claim that unreliable verification disrupts performance consolidation.

### 5.6 Ablation: Verifier Noise Injection

Of the 160 tasks, 64 (40.0%) received ablation (target: 30%; realized higher due to per-task sampling with fixed seeds). Collapse distributions:

| Condition | Mean C | Std C | n |
|---|---|---|---|
| Clean (no ablation) | 0.1807 | 0.2139 | 96 |
| Ablated (noise injected) | 0.2659 | 0.2072 | 64 |
| Difference | +0.0852 | — | — |
| Cohen's d proxy | 0.404 | — | — |

The ablation effect is small (d ≈ 0.40) by conventional standards. This is not surprising: ablation noise is applied on top of already-present verifier reliability effects, and the additional perturbation N(0, 0.20) produces a detectable but not dramatic shift. The clean-vs-ablated comparison does not control for regime (V level), which confounds this estimate — the ablation was applied uniformly across conditions, meaning that V=low conditions (already degraded) received the same noise injection as V=high conditions. A regime-stratified ablation analysis would require more observations than the current experiment provides.

**Not statistically confirmed:** The ablation effect magnitude (d = 0.40) is not validated against a permutation null distribution. Given the simulation structure, a permutation test is feasible in future work.

### 5.7 Drift Analysis

Step-to-step invariant drift for non-zero drift records (n = 110 of 120 eligible steps):

| Statistic | Value |
|---|---|
| Mean | 0.2047 |
| Std | 0.1514 |
| 25th percentile | 0.0943 |
| 75th percentile | 0.3079 |
| Maximum | 0.6667 |
| Fraction > 0.05 | 92.7% |

Drift is notably high (mean 0.205) relative to the [0, 1] scale of individual invariant dimensions. This reflects the 4-task sequence length: with only 4 observations per condition and 12 steps each, invariant vectors move substantially between tasks as random seed variation materializes. The maximum drift of 0.667 occurs in a transition where a task achieves perfect success (v = [1.0, 1.0, 0.0, 1.0]) following a partially failed task, producing a large L1 displacement. Six global changepoints were detected in the full 160-record collapse sequence.

---

## 6. Discussion

### 6.1 The Verifier Anchors Performance

The dominant finding is that verifier reliability creates a clean partition in the phase diagram. Every one of the four STABLE regimes has V=high; every collapsing regime has V=low. This is not merely a main effect — the M × V interaction (η² = 0.467) reveals that monitoring intensity differentially matters depending on verifier reliability. When the verifier is already accurate, additional monitoring contributes little. When the verifier is noisy, monitoring acts as a partial corrective.

This *asymmetric buffering* property has a natural interpretation in real agent systems: a high-quality evaluator (whether automated or human) makes monitoring intensity secondary, because the signal itself is reliable. A degraded evaluator creates a dependency on richer execution context (monitoring) to maintain acceptable performance. The simulation makes this dynamic explicit; whether it holds for real LLM agents is an empirical question this paper does not answer.

### 6.2 Structure vs. Artifact

The PARTIAL_STRUCTURE classification — the central finding — reflects a genuine ambiguity. The verifier-induced patterns are internally consistent: the same factor combination produces similar outcomes in adjacent seeds. But the 30% of seed pairings that *disagree* on regime label (transition stability = 0.706, not ≥0.70 threshold for strong structure) and the moderate invariance (0.540, not ≥0.65) indicate that the patterns are not robust enough to be called stable regimes without qualification.

This ambiguity is informative in itself. If a simulation with *known*, *fixed* generative parameters produces only moderate regime stability, it suggests that the notional concept of a "stable failure regime" requires conditions (larger N, longer tasks, more seeds) beyond what a small factorial experiment can confirm. In real LLM deployments, where the generative process is far noisier, claiming stable failure regimes from small-N evaluation runs would be epistemically aggressive.

### 6.3 Entropy as a Null Factor

The near-zero entropy main effect (η² = 0.005) is perhaps the most practically relevant single result. In our parameterization, prompt entropy adds noise to success probability but does not systematically shift the mean. This suggests that *variability in task specification* (high prompt entropy) does not independently drive collapse — what matters is whether the *feedback* signal is reliable (verifier) and whether the *execution state* is well-observed (monitoring). If this finding transfers to real agents, it argues against prompt-diversity interventions as a primary strategy for preventing agent collapse, relative to verifier calibration.

### 6.4 Evaluation-Induced Structure

A deeper methodological concern underlies this entire paper. The PPM-EA simulation was designed with specific parameter choices (base_performance = 0.70, verifier_boost = 0.15, monitoring_boost = 0.12) that make verifier the dominant factor by construction. The η² finding therefore reflects the *experimental design* as much as any discovery about agent dynamics. A simulation with monitoring_boost = 0.30 and verifier_boost = 0.05 would produce a monitoring-dominant result. The framework is a tool for testing hypotheses, not for generating ground truth about what dominates in practice.

This is not a critique of the approach — controlled simulation is a legitimate scientific method — but it demands that the connection between simulation findings and real-agent claims be made explicit and cautiously.

---

## 7. Limitations

**L1: Simulation validity gap.** The most fundamental limitation is that PPM-EA simulates agent behavior via parameterized success probabilities. No LLM inference occurs; no actual tool calls are made; no real verifier is invoked. The simulation captures the *structure* of the experimental design but not the complex, non-linear dynamics of actual LLM agents operating in tool-use environments. All findings should be treated as hypotheses about real systems, not validated claims.

**L2: Design-induced dominance.** As noted in Section 6.4, the verifier-dominant finding partially reflects the parameter choices in the simulation. Without an independent empirical prior on appropriate parameter values, there is no guarantee that the chosen parameters correspond to a realistic operating regime.

**L3: Small N.** 160 records from 40 conditions with 5 seeds provides limited statistical power. No significance tests were performed; the η² values are descriptive. With n = 4 tasks per condition and n = 20 observations per factor level (4 tasks × 5 seeds), confidence intervals on mean collapse would be wide. The invariance score (0.540) and transition stability (0.706) are point estimates without uncertainty quantification.

**L4: Non-stratified ablation.** The 30% ablation target was applied uniformly, not stratified by verifier level. This conflates the ablation effect with the verifier main effect and prevents clean isolation of additional noise sensitivity above and beyond verifier degradation. A stratified design is needed to isolate the ablation's independent contribution.

**L5: Binary factors only.** Monitoring, verifier, and entropy are each operationalized as binary. Real systems exist on continuous spectra; the two-level parameterization may miss non-linearities (e.g., a verifier at 70% accuracy may behave qualitatively differently from one at 50% or 90%).

**L6: No time-series structure.** The 4-task sequence per condition does not encode temporal dependencies: each task's success probability is independently sampled. Real agent trajectories exhibit path-dependence — prior failures affect strategy, tool selection, and memory state. The drift metric captures surface variation in invariant vectors but does not model the underlying dynamical system.

**L7: Single simulation run.** The entire experiment completes in 0.036 seconds, producing a single realization of the stochastic process. While five seeds provide limited variance, there is no ensemble averaging or bootstrap procedure to characterize the uncertainty in the reported statistics.

**L8: Regime taxonomy is arbitrary.** The four-category regime taxonomy (stable/marginal/collapsing/collapsed) uses fixed thresholds (C < 0.25, < 0.50, < 0.75, ≥ 0.75) without principled derivation. Alternative thresholds would change regime membership and transition stability estimates.

---

## 8. Conclusion

We presented PPM-EA, a simulation framework for studying evaluation-induced structure in agent performance under closed-loop feedback. Across a 2³ factorial experiment with 5 seeds and 160 task records, we found partial evidence for stable failure regimes: verifier reliability is the dominant factor (η² = 0.395 as main effect, rising to 0.472 in the three-way interaction), and the phase diagram partitions cleanly along the verifier axis. However, cross-seed transition stability of 0.706 and invariance of 0.540 prevent a strong-regime classification. The entropy factor shows negligible independent effect (η² = 0.005). Verifier noise ablation produces a small, detectable effect on collapse scores (d ≈ 0.40).

The central answer to the research question is: *within this simulation, partial structure exists — but the structure is insufficiently stable across seeds and conditions to conclude that self-sustaining failure regimes arise purely from factor interactions rather than from the evaluation design.* The simulation provides a controlled environment in which this distinction can be studied; extending the framework to real LLM agents with actual verifiers and live execution is the primary direction for future work.

**Reproducibility.** All code, configuration, and raw results (1,920 step observations, 160 task records) are available at the repository accompanying this submission. The experiment requires only `numpy` and `pyyaml` and completes in under one second on any modern CPU.

---

## Acknowledgments

*[Omitted for anonymous review.]*

---

## References

*[CITATION] Chen, M. et al. (2021). Evaluating large language models trained on code. arXiv:2107.03374.*

*[CITATION] Yao, S. et al. (2023). τ-bench: A benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045.*

*[CITATION] LangChain AI. (2024). LangGraph: A library for building stateful, multi-actor applications with LLMs.*

*[CITATION] Wu, Q. et al. (2023). AutoGen: Enabling next-gen LLM applications via multi-agent conversation. arXiv:2308.08155.*

*[CITATION] Zheng, L. et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS 2023.*

*[CITATION] Tononi, G. et al. (2016). Integrated information theory: from consciousness to its physical substrate. Nature Reviews Neuroscience.*

---

## Appendix A: Full Interaction Effect Table

| Interaction | η² | Interpretation |
|---|---|---|
| monitoring | 0.0595 | Small main effect |
| verifier | 0.3950 | Large main effect, dominant single factor |
| entropy | 0.0047 | Negligible main effect |
| monitoring × verifier | 0.4674 | Large interaction |
| monitoring × entropy | 0.0644 | Small interaction |
| verifier × entropy | 0.3998 | Large, tracks verifier main |
| monitoring × verifier × entropy | **0.4724** | Dominant (marginally above M×V) |

## Appendix B: Per-Regime Phase Diagram (Full)

| M | V | E | Mean C | Std C | CV | Dominant label |
|---|---|---|---|---|---|---|
| high | high | low | 0.043 | 0.051 | 1.188 | stable |
| high | high | high | 0.060 | 0.077 | 1.280 | stable |
| low | high | low | 0.093 | 0.085 | 0.922 | stable |
| low | high | high | 0.122 | 0.113 | 0.923 | stable |
| high | low | low | 0.260 | 0.166 | 0.640 | marginal |
| high | low | high | 0.287 | 0.214 | 0.745 | marginal |
| low | low | low | 0.406 | 0.208 | 0.513 | collapsing |
| low | low | high | 0.448 | 0.224 | 0.501 | collapsing |

## Appendix C: Simulation Parameters

```yaml
simulation:
  base_performance: 0.70
  monitoring_boost: 0.12
  verifier_boost: 0.15
  verifier_penalty: 0.10
  entropy_noise_high: 0.12
  entropy_noise_low: 0.03
  ablation_prob: 0.30
  ablation_noise: 0.20

thresholds:
  collapse_threshold: 0.40
  changepoint_delta: 0.30
  changepoint_window: 3
```
