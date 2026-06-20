# Persistent Performance Models for Failure Regime Analysis in Simulated LLM Agents: A Controlled Ablation Study

**Anonymous Submission**
*NeurIPS 2026 Workshop on Evaluating Evaluations of Language Models (EELM)*

---

## Abstract

We present PPM-EA (Persistent Performance Model – Execution Anchored Drift Analysis), a simulation framework for studying whether stable failure regimes emerge in agents operating under closed-loop feedback. Across two complementary experiments—a 2³ factorial grid (N=160 task records) and a five-condition verifier study (N=400)—we examine how monitoring intensity, verifier reliability, and prompt entropy interact to produce measurable performance collapse. Our primary finding is *partial structure*: in Experiment 1, verifier reliability is the dominant single factor (η²=0.395), with the three-way interaction explaining the most variance overall (η²=0.472); however, cross-seed transition stability (0.706) and invariance (0.540) fall short of strong-regime criteria. In Experiment 2, isolating the verifier to an observation-only role reveals a *dominance inversion*: monitoring rises to η²=0.238 on true collapse while verifier type drops to η²=0.005, with 35.7% of observed collapse variance attributable to verifier observation artifact. We interpret these findings conservatively: the simulation produces interpretable structure, but its generalizability to real LLM agents is unconfirmed. All code, configuration, and logs are released for reproducibility.

---

## 1. Introduction

The evaluation of large language model (LLM) agents confronts a structural problem that benchmarks have largely set aside: the apparatus used to *measure* agent performance is entangled with the process that *produces* that performance. When an automated verifier decides whether an agent's step succeeded, and that decision influences what the agent does next, measured collapse is a function of both the agent and the evaluator. Distinguishing these contributions requires experimental control that standard benchmarks do not provide.

This entanglement has practical consequences. Consider SWE-bench [Chen et al., 2021], where pass rates on automated test suites define success. If the test suite is incomplete or inconsistent, observed pass rates reflect test quality as much as agent capability. The same concern applies to τ-bench [Yao et al., 2023], AutoGen [Wu et al., 2023], and LangGraph-based evaluations, where multi-step verification chains compound individual step errors. Published work acknowledges verifier limitations informally, but no controlled study has quantified how much of an agent's observed performance trajectory is attributable to verifier properties versus agent behavior.

We address this gap with two controlled experiments. Our research question is:

> *Do stable failure regimes exist in agents under closed-loop feedback, or are observed performance patterns predominantly artifacts of the evaluation procedure?*

**Contributions.** (1) We define PPM-EA, a minimal simulation framework that operationalizes monitoring intensity, verifier reliability, and prompt entropy as independent experimental factors. (2) We conduct a 2³ factorial experiment (Experiment 1) that characterizes collapse structure under controlled variation. (3) We conduct a verifier study (Experiment 2) that isolates the verifier to an observation-only role, enabling direct measurement of verifier-induced artifact. (4) We report a *dominance inversion*: monitoring, not verifier, is the dominant factor on true (verifier-agnostic) collapse, but verifier noise masks this signal in apparent measurements. (5) We release all code, configurations, and logs.

**Scope.** All results are properties of the simulation's parameterization. We make no claim that these findings characterize real deployed LLM agents. The contribution is the experimental methodology and the quantified relationship between verifier type and collapse attribution, which we offer as a template for future empirical study.

---

## 2. Background

**Agent evaluation benchmarks.** SWE-bench [Chen et al., 2021] and its successors evaluate code agents against automated test suites. τ-bench [Yao et al., 2023] extends evaluation to tool-use in retail and airline domains. Both treat verifier correctness as a fixed background condition, not a variable. Failure mode taxonomies [Shen et al., 2024] identify categories of agent error but do not model the interaction between monitoring scaffolding and verifier reliability.

**LLM-as-judge reliability.** Zheng et al. [2023] demonstrate systematic biases (position bias, verbosity preference) in LLM-based evaluators. Rabinovich et al. [2024] show that evaluation consistency degrades under prompt paraphrase. These findings establish that verifiers are not neutral observers, motivating our treatment of verifier type as an experimental variable.

**Evaluation-induced structure.** In reinforcement learning, reward hacking [Krakovna et al., 2020] and distributional shift [Leike et al., 2018] describe behavioral drift caused by optimization pressure on imperfect reward functions. Our collapse metric operationalizes an analogous concept for supervised evaluation: persistent decline in the signal that a verifier reports, regardless of whether the decline reflects true agent behavior or verifier error.

**Gap.** No prior work has conducted a controlled ablation isolating the verifier's observation contribution to apparent performance collapse in multi-step agent tasks. PPM-EA is designed to fill this gap at the simulation level.

---

## 3. Framework

### 3.1 Experimental Factors

We define three binary factors representing evaluable dimensions of an agent's operating environment.

**Monitoring intensity** (M ∈ {low, high}): degree to which execution state is observed. *High monitoring* adds +0.12 to the agent's base success probability in the simulation, reflecting the intuition that richer execution context improves task completion.

**Verifier reliability** (V ∈ {high, low}): accuracy of the correctness signal. In Experiment 1, *high* reliability adds +0.15 to success probability; *low* subtracts −0.10. This models verifier reliability as a feedback quality factor that affects what the agent can achieve. In Experiment 2, the verifier is reclassified as an *observation channel* that does not affect the agent's true success probability.

**Prompt entropy** (E ∈ {low, high}): variability of task specification. Operationalized as the standard deviation of Gaussian noise on success probability: σ=0.12 (high) or σ=0.03 (low).

### 3.2 Persistent Performance Model

For each task execution of n=12 steps, we compute a four-dimensional *invariant vector* **v** ∈ [0,1]⁴:

| Dim. | Symbol | Definition |
|---|---|---|
| 0 | v₁ | Mean step success (success rate) |
| 1 | v₂ | 1 − σ(steps), inverse step variance |
| 2 | v₃ | P(successₜ \| failureₜ₋₁) (recovery rate) |
| 3 | v₄ | Fraction of 3-step windows with uniform outcome (plateau rate) |

The PPM maintains a rolling history of invariant vectors across a condition's sequential tasks. Step drift dₜ = mean L₁ distance between consecutive invariant vectors.

### 3.3 Collapse Score

The collapse score C ∈ [0,1] for a single task is:

**C = 0.5 · (1 − v₁) + 0.5 · s**

where s is the fraction of non-overlapping 3-step windows with mean step success below threshold θ=0.40. The first term captures *failure magnitude*; the second captures *failure persistence*. Both components are required because transient failures differ qualitatively from sustained ones.

Regime labels: *stable* (C<0.25), *marginal* (0.25–0.50), *collapsing* (0.50–0.75), *collapsed* (C≥0.75).

### 3.4 Analysis Metrics

**RDIS (Regime Dominant Interaction Score).** For each factor subset F ⊆ {M,V,E}, we compute η² = SS_between(F) / SS_total on collapse scores. The subset maximizing η² is the dominant interaction. η² is an *effect size estimate*, not a hypothesis test outcome.

**CVC (Cross-Verifier Consistency).** For each (M,E,seed,task) tuple, we have C measurements under k verifier types. CVC = 1 − mean(std_{verifier}/0.5), normalized by the maximum possible standard deviation for [0,1] values.

**VSI (Verifier Sensitivity Index).** For each (M,E) condition, the coefficient of variation (CV = std/mean) of per-verifier mean apparent collapse. High VSI indicates that the measured collapse depends strongly on verifier choice.

**CCS (Corrected Collapse Score).** Collapse computed from *true steps* rather than reported steps. CCS = collapse_detector.score(true_steps). This is verifier-agnostic ground truth.

**Artifact fraction.** 1 − Var(true_collapse) / Var(apparent_collapse). Fraction of observed collapse variance that is not present in ground-truth collapse.

---

## 4. Experiment 1: Three-Factor Grid

### 4.1 Setup

We construct a full 2³ factorial grid across M, V, E, replicated over 5 seeds (42–46), with 4 sequential tasks per condition and 12 steps per task. This yields 40 unique conditions × 4 tasks = **160 task records** and 1,920 individual step observations. Wall time: 0.035 seconds (pure Python, no GPU).

Ablation: approximately 30% of tasks receive an additional Gaussian perturbation N(0, 0.20) on success probability, modeling stochastic verifier noise.

### 4.2 Results

**Global summary.** Mean collapse: 0.215 (std: 0.213). Mean step drift: 0.141. Six global changepoints detected (sliding-window, δ=0.30).

**Factor main effects** (Table 1):

*Table 1. Factor main effects (η²) and mean collapse by level.*

| Factor | η² | Level A mean ± std | Level B mean ± std |
|---|---|---|---|
| Verifier | **0.395** | high: 0.080 ± 0.090 | low: 0.350 ± 0.219 |
| Monitoring | 0.059 | low: 0.267 ± 0.233 | high: 0.162 ± 0.181 |
| Entropy | 0.005 | low: 0.200 ± 0.202 | high: 0.230 ± 0.227 |

Verifier reliability explains 39.5% of total collapse variance as a main effect, approximately 6.6× more than monitoring (5.9%) and 85× more than entropy (0.5%).

**Interaction effects** (Table 2):

*Table 2. All η² values. Dominant interaction in bold.*

| Interaction | η² |
|---|---|
| **M×V×E** | **0.472** |
| M×V | 0.467 |
| V×E | 0.400 |
| V (main) | 0.395 |
| M×E | 0.064 |
| M (main) | 0.059 |
| E (main) | 0.005 |

The three-way interaction achieves the highest η² (0.472), marginally exceeding M×V (0.467). The near-equality indicates entropy contributes minimally beyond the M×V term. Entropy's near-zero main effect (η²=0.005) is the sharpest null result: prompt variability, modeled as Gaussian noise on success probability, does not drive systematic collapse.

**Phase diagram** (Figure 1). All four stable regimes (C<0.25) share V=high. All four marginal-to-collapsing regimes share V=low. Monitoring provides monotone separation within each verifier level: the M=high,V=low regime collapses at 0.260 versus M=low,V=low at 0.406 (Δ=0.154), while the same monitoring gap under V=high is only Δ=0.050.

**Regime distribution.** Stable: 101 (63.1%); Marginal: 41 (25.6%); Collapsing: 13 (8.1%); Collapsed: 5 (3.1%).

**Cross-seed stability.** Per-seed mean collapse ranges from 0.184 (seed=42) to 0.264 (seed=45), a spread of 0.080. Transition stability is 0.706, falling short of the 0.70 threshold for strong-structure classification. Invariance score is 0.540.

**Classification: PARTIAL_STRUCTURE.** The experiment does not meet strong-structure criteria (invariance>0.65 AND RDIS>0.30 AND stability>0.70). Evidence for stable failure regimes is present but not robust across seeds.

**Ablation.** Clean tasks: mean C=0.181 (n=96). Ablated tasks: mean C=0.266 (n=64). Cohen's d proxy: 0.40 [small]. This effect is not validated against a permutation null.

---

## 5. Experiment 2: Verifier Study

### 5.1 Motivation and Design

Experiment 1 treats verifier reliability as a *feedback quality* factor: the verifier's accuracy affects what the agent achieves. Experiment 2 separates the verifier's *observation* function from its feedback role. Here, true success probability depends only on monitoring and entropy; the verifier observes true steps and reports them, possibly incorrectly, but does not influence what the agent does. This design isolates verifier-attributable measurement error.

**Grid.** 5 verifier types × 2 (M) × 2 (E) × 5 seeds × 4 tasks = **400 task records**.

**Verifier types** (Table 3):

*Table 3. Verifier type error models.*

| Type | Model | Sensitivity | Specificity |
|---|---|---|---|
| `high_reliability` | Accurate automated checker | 0.95 | 0.90 |
| `low_reliability` | Mediocre checker | 0.75 | 0.70 |
| `human_sim` | Leniency bias + anchoring (autocorrelated) | 0.88 (base) | 0.72 (base) |
| `random_baseline` | Ignores agent completely | 0.50 | 0.50 |
| `ensemble_3` | Majority vote: high + medium + low | ~0.95 (net) | ~0.90 (net) |

The `human_sim` verifier implements two structured human biases: (1) *leniency*—base specificity of 0.72 means 28% of true failures are reported as successes; (2) *anchoring*—observed outcomes shift future ratings by ±0.04–0.06, creating autocorrelated errors not present in iid verifiers.

For each task, we store both `true_steps` (ground truth) and `reported_steps` (verifier output), enabling direct computation of CCS and verifier bias.

### 5.2 Results

**Core metrics.** CVC=0.703; VSI=0.410; Artifact fraction=0.357; True transition stability=0.685.

**Verifier attribution** (Table 4):

*Table 4. Mean bias (apparent − true collapse) per verifier type.*

| Verifier | Mean bias | |Bias| | Std | Interpretation |
|---|---|---|---|---|
| `ensemble_3` | +0.004 | 0.062 | 0.090 | Best observer |
| `high_reliability` | +0.020 | 0.061 | 0.089 | Near-ideal |
| `human_sim` | +0.003 | 0.081 | 0.114 | Zero mean bias; variance from anchoring |
| `low_reliability` | +0.144 | 0.178 | 0.179 | Systematic upward inflation |
| `random_baseline` | +0.280 | 0.309 | 0.214 | 280% inflation in best-case condition |

The `random_baseline` produces mean apparent collapse of 0.460 on identical agent behavior that generates true collapse of 0.180—an inflation of +0.280 (+156% of true value). This result confirms the null hypothesis for the baseline: 100% of the `random_baseline`'s apparent collapse signal is artifact.

The `human_sim` verifier's near-zero mean bias (+0.003) coexists with higher absolute error (0.081) than `high_reliability` (0.061), reflecting the anchoring mechanism's variance-inflating effect without systematic directional error.

**RDIS inversion** (Table 5, Figure 4). This is the central finding.

*Table 5. η² on apparent vs. true collapse for key factors.*

| Factor | η² (apparent) | η² (true) | Interpretation |
|---|---|---|---|
| Verifier type | 0.254 | **0.005** | Observation artifact |
| Verifier×Entropy | 0.255 | 0.009 | Observation artifact |
| Monitoring | 0.055 | **0.238** | Real agent signal |
| Monitoring×Entropy | 0.057 | **0.245** | Real agent signal |
| Entropy | 0.001 | 0.004 | Negligible |

On *apparent* collapse, verifier type is the dominant factor (η²=0.254). On *true* collapse, verifier type drops to η²=0.005 (consistent with zero, as expected by design), while monitoring rises to η²=0.238. Monitoring×Entropy achieves η²=0.245 on true collapse, revealing a genuine interaction obscured in Experiment 1's apparent measurements.

**Phase diagram divergence** (Figure 5). Verifier-induced divergence is asymmetric: M=high conditions show larger divergence (+0.117 to +0.129) than M=low conditions (+0.055 to +0.060). This is mechanistically consistent: when true collapse is low (M=high, true C≈0.09), even moderate verifier noise constitutes a large relative inflation. When true collapse is high (M=low, true C≈0.27), the same absolute noise is proportionally smaller.

---

## 6. Discussion

### 6.1 Two Different Verifier Questions

Experiments 1 and 2 ask complementary questions that should not be conflated. Experiment 1 asks: *does the quality of verifier feedback change what agents achieve?* Its answer—verifier reliability dominates collapse (η²=0.395)—reflects a genuine feedback mechanism. Agents receiving poor-quality feedback achieve lower success rates. This is not an artifact; it is a property of the closed-loop system.

Experiment 2 asks: *given fixed agent behavior, how much does verifier choice distort what we measure?* Its answer is that 35.7% of observed variance is verifier-induced artifact (the artifact fraction), and that verifier type alone explains η²=0.254 of apparent collapse variance despite having zero effect on true behavior.

Both effects are present in real evaluation systems, superimposed. Separating them requires the design we employ: an observation-only verifier channel with stored ground truth.

### 6.2 The Monitoring Inversion

The most actionable finding is that monitoring—not verifier—is the dominant factor on true agent performance (η²=0.238). In Experiment 1, monitoring's main effect is η²=0.059, dwarfed by verifier's 0.395. This disparity arises because Experiment 1's verifier factor modifies *true_prob* directly, giving it a structural advantage in the RDIS calculation. When the verifier is restricted to observation only (Experiment 2), monitoring's true contribution is revealed.

This suggests a practical hypothesis for real systems: interventions targeting monitoring quality (richer execution context, better state tracking, finer-grained logging) may yield larger real performance gains than interventions targeting verifier accuracy—despite verifier reliability appearing dominant in naive measurements. **This remains a hypothesis; we have not tested it on real agents.**

### 6.3 Partial Structure as a Finding

The PARTIAL_STRUCTURE classification from Experiment 1 is a substantive result, not a failure. It indicates that the simulation produces non-trivial factor effects (transition stability=0.706 is close to the strong-structure threshold of 0.70) but that cross-seed variance prevents confident identification of stable failure regimes from the current sample. This is scientifically informative: if a simulation with *known fixed parameters* cannot reliably produce stable regimes at N=160, then claims of stable failure regimes in real agents based on comparably small evaluation sets should be treated with caution.

### 6.4 Human-Sim Verifier Findings

The `human_sim` verifier, designed to exhibit leniency and anchoring biases, produces near-zero mean bias (+0.003) but higher variance than `high_reliability`. The expected positive autocorrelation from anchoring was not clearly observed (r=−0.022 in reported steps, vs. r=−0.103 for `random_baseline`). Both values are near zero and negative; the difference is small. We interpret this as the anchoring effect being weaker than the base step-level variance, which dominates the autocorrelation estimate at n=12 steps per task. Observing the anchoring mechanism clearly would likely require longer task sequences.

---

## 7. Limitations

We state limitations bluntly. Readers should weight the findings accordingly.

**L1 — Simulation validity gap.** No LLM inference occurs. Success probabilities are drawn from parameterized Gaussian processes. The simulation captures the *logical structure* of evaluation-agent interaction but not the complex, non-linear dynamics of real systems. Findings are properties of the simulation, not empirical claims about deployed agents.

**L2 — Design-induced effect sizes.** Verifier dominance in Experiment 1 (η²=0.395) is a consequence of the chosen parameter magnitudes (verifier_boost=0.15 > monitoring_boost=0.12). A simulation with monitoring_boost=0.25 and verifier_boost=0.05 would invert this result. There is no empirical prior constraining these parameters to their real-world values.

**L3 — No statistical inference.** All η² values are point estimates from N=160 and N=400. We performed no hypothesis tests, computed no confidence intervals, and ran no permutation tests. The values should be read as *within-simulation effect sizes*, not as independently validated empirical quantities.

**L4 — Small sample, high variance.** With 4 tasks per condition and 5 seeds, per-condition estimates have wide implicit uncertainty intervals. Cross-seed collapse ranges from 0.184 to 0.264 (range 0.080) even for the same factor combination, illustrating this variance.

**L5 — Binary factors.** All three factors are binary. Real systems exist on continuous spectra; the two-level design misses non-linearities and cannot characterize dose-response relationships.

**L6 — No temporal dependencies.** Task success probabilities are drawn independently. Real agent trajectories exhibit path-dependence: prior failures affect memory, strategy, and tool state. The drift metric captures surface variation in invariant vectors but does not model the underlying dynamical system.

**L7 — Non-stratified ablation.** The 30% ablation in Experiment 1 is applied uniformly across conditions, not stratified by verifier level. The ablation estimate (d=0.40) conflates verifier-level effects with ablation effects and cannot be cleanly interpreted as an independent ablation contribution.

**L8 — Anchoring mechanism underperforms.** The `human_sim` verifier's anchoring model did not produce clear positive autocorrelation in reported steps (r≈−0.022). The mechanism is present in the code but its practical effect is weak at n=12 steps. The structured human-like bias we intended to model is only partially instantiated.

---

## 8. Conclusion

PPM-EA is a controlled simulation framework for studying the contribution of verifier properties to apparent agent failure. Across 560 task records in two experiments, we find:

1. **Partial structure** (Experiment 1): factor effects on collapse are real but not robustly stable across seeds. Transition stability=0.706, invariance=0.540; PARTIAL_STRUCTURE classification.

2. **Verifier dominance reflects two distinct mechanisms** (Experiments 1 and 2): in feedback mode (Exp. 1), verifier reliability drives agent performance (η²=0.395, real); in observation mode (Exp. 2), verifier type drives measurement artifact (η²=0.254 apparent, 0.005 true).

3. **Monitoring is the dominant real factor** (Experiment 2): η²(monitoring|true)=0.238, suppressed to 0.055 in apparent measurements by verifier noise.

4. **Artifact fraction is substantial**: 35.7% of observed collapse variance is verifier-induced. A random verifier inflates collapse by +0.280 absolute on the same agent.

**Answer to the research question.** The simulation suggests that both (A) real structure and (B) verifier artifact contribute to observed performance patterns. Neither explanation alone is sufficient. The relative contribution depends critically on whether the verifier influences agent feedback (favoring (A)) or merely reports outcomes (favoring (B)). Real evaluation systems typically combine both, in proportions that are unknown without controlled studies of the kind PPM-EA enables.

We offer this framework—not its findings—as the primary contribution.

---

## References

Chen, M. et al. (2021). Evaluating large language models trained on code. *arXiv:2107.03374*.

Krakovna, V. et al. (2020). Avoiding side effects in complex environments. *NeurIPS 2020*.

Leike, J. et al. (2018). AI safety gridworlds. *arXiv:1711.09883*.

Rabinovich, E. et al. (2024). Predicting LLM evaluation consistency. *arXiv:2404.13009*.

Shen, X. et al. (2024). Towards understanding long-horizon LLM agent failure. *arXiv:2402.01695*.

Wu, Q. et al. (2023). AutoGen: enabling next-gen LLM applications via multi-agent conversation. *arXiv:2308.08155*.

Yao, S. et al. (2023). τ-bench: a benchmark for tool-agent-user interaction in real-world domains. *arXiv:2406.12045*.

Zheng, L. et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023*.

---

## Appendix A — Simulation Parameters

```yaml
# Experiment 1  (config/regimes.yaml)
simulation:
  base_performance: 0.70
  monitoring_boost: 0.12
  verifier_boost:   0.15
  verifier_penalty: 0.10
  entropy_noise_high: 0.12
  entropy_noise_low:  0.03
  ablation_prob: 0.30
  ablation_noise: 0.20

# Experiment 2  (config/verifier_study.yaml — verifier section)
verifiers:
  high_reliability:  {sensitivity: 0.95, specificity: 0.90}
  low_reliability:   {sensitivity: 0.75, specificity: 0.70}
  human_sim:         {base_sensitivity: 0.88, base_specificity: 0.72,
                      anchor_boost: 0.06, anchor_penalty: 0.04}
  random_baseline:   {p: 0.50}
  ensemble_3:        {members: [{sens:0.95,spec:0.90},{sens:0.85,spec:0.80},{sens:0.75,spec:0.65}]}
```

## Appendix B — Full RDIS Table (Experiment 1)

| Interaction | η² |
|---|---|
| M×V×E | 0.4724 |
| M×V | 0.4674 |
| V×E | 0.3998 |
| V | 0.3950 |
| M×E | 0.0644 |
| M | 0.0595 |
| E | 0.0047 |

## Appendix C — Per-Seed Collapse (Experiment 1)

| Seed | Mean C | Std C |
|---|---|---|
| 42 | 0.1841 | 0.2015 |
| 43 | 0.2047 | 0.1725 |
| 44 | 0.1971 | 0.1669 |
| 45 | 0.2641 | 0.2488 |
| 46 | 0.2240 | 0.2604 |

Seeds 42–44 cluster tightly (range 0.026); seeds 45–46 are elevated with higher variance. No cause for this seed-level disparity has been identified beyond random variation in the stochastic simulation.

## Appendix D — Verifier Study: Invariant Vector Comparison

Mean invariant vectors by verifier level (Experiment 1, aggregated):

| Level | v₁ (success) | v₂ (stability) | v₃ (recovery) | v₄ (plateau) |
|---|---|---|---|---|
| V=high | 0.876 | 0.733 | 0.726 | 0.691 |
| V=low | 0.614 | 0.562 | 0.675 | 0.321 |

Largest separation: v₄ (plateau rate, Δ=0.370). Smallest: v₃ (recovery rate, Δ=0.051). The plateau rate difference suggests that reliable verifier feedback promotes sustained success windows; unreliable feedback disrupts consolidation. This interpretation is speculative given the simulation's parameterization.
