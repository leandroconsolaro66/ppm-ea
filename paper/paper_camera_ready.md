# Persistent Performance Models for Failure Regime Analysis in Simulated LLM Agents: A Controlled Ablation Study

**Anonymous Authors**
*NeurIPS 2026 Workshop on Evaluating Evaluations of Language Models (EELM)*

---

## Abstract

We present a simulation study of evaluation-induced structure in LLM agent performance measurement. PPM-EA (Persistent Performance Model — Execution Anchored Drift Analysis) is a controlled framework in which monitoring intensity, verifier reliability, and prompt entropy are varied as independent experimental factors; all findings are properties of the simulation's parameterization. Across two complementary experiments — a 2³ factorial grid (N=160 task records, Experiment 1) and a five-condition verifier study (N=400, Experiment 2) — we examine how these factors interact to produce measurable performance collapse. Experiment 1 yields *partial structure*: verifier reliability is the dominant single factor (η²=0.395), the three-way interaction explains η²=0.472 of collapse variance, yet cross-seed transition stability (0.706) and invariance (0.540) fall short of strong-structure thresholds. Experiment 2 isolates the verifier to an observation-only channel and reveals a *dominance inversion*: monitoring intensity rises to η²=0.238 on verifier-agnostic (true) collapse while verifier type drops to η²=0.005; 35.7% of observed collapse variance is attributable to verifier observation artifact. A small external probe with a real local LLM (N=72 step records, gemma4:latest) provides directional confirmation: a format-biased verifier rejects 100% of correct low-monitoring responses while the ground-truth proxy passes 77.8%, yielding a format-artifact bias of +0.722 in a real inference loop. We offer the framework and its experimental methodology — not the simulation findings as universal claims — as the primary contribution. Code, configurations, and logs are released for full reproducibility.

---

## 1. Introduction

Evaluating LLM agents is structurally different from evaluating static model outputs. When an agent operates in a multi-step loop, the verifier that decides whether each step succeeded is not a neutral observer: its decisions feed back into what the agent does next, entangling measured performance with evaluator properties. Existing benchmarks — SWE-bench [Jimenez et al., 2024], τ-bench [Yao et al., 2024], AutoGen evaluations [Wu et al., 2023] — treat verifier correctness as a fixed background condition rather than an experimental variable. As a consequence, observed agent collapse could reflect true capability degradation, verifier noise, monitoring gaps, or some combination of all three.

To our knowledge, no controlled study has quantified how much of an agent's observed performance trajectory is attributable to verifier properties versus agent behavior in a fully isolated experimental setting. We design two experiments to address this gap.

**Research question.** *Do stable failure regimes exist in agents under closed-loop feedback, or are observed performance patterns predominantly artifacts of the evaluation procedure?*

**Contributions.** (1) We define PPM-EA, a minimal simulation framework that operationalizes monitoring intensity, verifier reliability, and prompt entropy as independent factors. (2) We conduct a 2³ factorial experiment (Experiment 1) characterizing collapse structure under controlled variation. (3) We conduct a verifier study (Experiment 2) that isolates verifiers to an observation-only role, enabling direct quantification of observation artifact. (4) We report a *dominance inversion*: monitoring — not verifier — is the dominant factor on true (verifier-agnostic) collapse, while verifier noise suppresses this signal in apparent measurements. (5) We release all code, configurations, and generated logs.

**Scope.** All results are properties of the simulation's parameterization. We make no claim that these findings characterize real deployed LLM agents. The contribution is an experimental methodology for separating verifier artifact from agent signal — a methodology that remains to be applied to real agent evaluation pipelines.

---

## 2. Background

**Agent evaluation benchmarks.** SWE-bench [Jimenez et al., 2024] evaluates code agents on real GitHub issue resolution using automated test suites. τ-bench [Yao et al., 2024] tests tool-use agents in retail and airline task domains. Both frameworks treat verifier correctness as a constant, not a factor. The evaluation apparatus is assumed reliable; performance variance is attributed entirely to agent behavior.

**LLM-as-judge reliability.** Zheng et al. [2023] document systematic biases in LLM-based evaluators — position bias, verbosity preference, and self-consistency failures — establishing that automated verifiers are not neutral observers. These findings motivate treating verifier type as an experimental variable in our framework.

**Evaluation-induced drift.** In reinforcement learning, reward hacking [Krakovna et al., 2020] and evaluation brittleness [Leike et al., 2017] demonstrate that optimization against imperfect feedback functions produces systematic behavioral distortion. Our collapse metric operationalizes an analogous concept for supervised multi-step agent evaluation: persistent decline in the verifier's reported success signal, regardless of whether that decline reflects true agent behavior or verifier error.

**Gap addressed.** No prior work has isolated the verifier's *observation* contribution to apparent performance collapse in multi-step agent evaluation under controlled conditions. PPM-EA fills this gap at the simulation level, with an explicit design that separates feedback quality (Experiment 1) from observation accuracy (Experiment 2).

---

## 3. Framework

### 3.1 Experimental Factors

Three binary factors operationalize evaluable dimensions of an agent's environment.

**Monitoring intensity** (M ∈ {low, high}): the degree to which execution state is observed. High monitoring adds +0.12 to the agent's base success probability, modeling the empirical intuition that richer context feedback improves task completion.

**Verifier reliability** (V ∈ {high, low}): the accuracy of the step-level correctness signal. In Experiment 1, high reliability adds +0.15 to success probability; low reliability subtracts −0.10. This models verifier reliability as a *feedback quality* factor that affects what the agent achieves. In Experiment 2, the verifier is reclassified as an *observation channel* only — it does not affect the agent's true success probability.

**Prompt entropy** (E ∈ {low, high}): task specification variability, operationalized as Gaussian noise on success probability with σ=0.12 (high) or σ=0.03 (low).

### 3.2 Persistent Performance Model

For each task execution of n=12 steps, we compute a four-dimensional invariant vector **v** ∈ [0,1]⁴:

| Dim. | Symbol | Definition |
|:--|:--:|:--|
| 0 | v₁ | Mean step success rate |
| 1 | v₂ | 1 − σ(steps): inverse step variance (stability) |
| 2 | v₃ | P(successₜ | failureₜ₋₁): recovery rate |
| 3 | v₄ | Fraction of 3-step windows with uniform outcome: plateau rate |

The PPM maintains a rolling history of invariant vectors across the sequential tasks of a condition. Step drift dₜ is the mean L₁ distance between consecutive invariant vectors.

### 3.3 Collapse Score

The collapse score C ∈ [0,1] for a single task is:

> **C = 0.5 · (1 − v₁) + 0.5 · s**

where s is the fraction of non-overlapping 3-step windows with mean step success below threshold θ=0.40. The first term captures *failure magnitude*; the second captures *failure persistence*. Both components are necessary: transient failures are qualitatively different from sustained performance decline.

Regime labels: *stable* (C < 0.25), *marginal* (0.25 ≤ C < 0.50), *collapsing* (0.50 ≤ C < 0.75), *collapsed* (C ≥ 0.75).

### 3.4 Analysis Metrics

**RDIS (Regime Dominant Interaction Score).** For each factor subset F ⊆ {M, V, E}, η² = SS\_between(F) / SS\_total on collapse scores. The subset maximizing η² is the dominant interaction. η² is an effect-size estimate, not a hypothesis test statistic.

**CVC (Cross-Verifier Consistency).** For each (M, E, seed, task) tuple, CVC = 1 − mean(σ\_verifier / 0.5), where σ\_verifier is the standard deviation of collapse scores across verifier types and 0.5 is the maximum possible standard deviation for [0,1]-valued quantities.

**VSI (Verifier Sensitivity Index).** For each (M, E) condition, the coefficient of variation (σ/μ) of per-verifier mean apparent collapse. High VSI indicates that measured collapse depends strongly on verifier choice.

**CCS (Corrected Collapse Score).** Collapse computed from *true steps* rather than reported steps: CCS = C(true\_steps). CCS is verifier-agnostic ground truth.

**Artifact fraction.** 1 − Var(true\_collapse) / Var(apparent\_collapse): the fraction of observed collapse variance not present in ground-truth collapse.

---

## 4. Experiment 1: Three-Factor Grid

### 4.1 Design

A full 2³ factorial grid over M, V, E is replicated across 5 random seeds (42–46), with 4 sequential tasks per condition and 12 steps per task: 40 unique conditions × 4 tasks = **160 task records**, 1,920 individual step observations. Wall time: 0.035 s (pure Python, no GPU).

As a secondary manipulation, approximately 30% of tasks receive an additional Gaussian perturbation N(0, 0.20) on success probability, modeling stochastic verifier noise (ablation condition).

### 4.2 Results

**Global summary.** Mean collapse: 0.215 (σ = 0.216). Mean step drift: 0.141. Six global changepoints detected (sliding-window, δ = 0.30).

**Factor main effects** (Table 1):

*Table 1. Factor main effects (η²) and mean collapse by level.*

| Factor | η² | Level A | Level B |
|:--|:--:|:--|:--|
| Verifier | **0.395** | high: 0.079 ± 0.090 | low: 0.350 ± 0.220 |
| Monitoring | 0.059 | low: 0.267 ± 0.235 | high: 0.162 ± 0.182 |
| Entropy | 0.005 | low: 0.200 ± 0.203 | high: 0.229 ± 0.228 |

Verifier reliability accounts for 39.5% of total collapse variance as a main effect — approximately 6.6× more than monitoring (5.9%) and 85× more than entropy (0.5%). However, this reflects Experiment 1's modeling choice: the verifier factor directly modifies the agent's true success probability (feedback quality). This design does not isolate verifier observation from verifier feedback.

**Interaction effects** (Table 2):

*Table 2. All η² values. Dominant interaction in bold.*

| Interaction | η² |
|:--|:--:|
| **M × V × E** | **0.472** |
| M × V | 0.467 |
| V × E | 0.400 |
| V (main) | 0.395 |
| M × E | 0.064 |
| M (main) | 0.059 |
| E (main) | 0.005 |

The three-way interaction achieves the highest η² (0.472), marginally exceeding M×V (0.467). Entropy's near-zero main effect (η²=0.005) is the sharpest null result: prompt variability, operationalized as Gaussian noise, does not drive systematic collapse independent of the other factors.

**Phase diagram** (Figure 1). All four stable-regime conditions (C < 0.25) share V=high. All four marginal-to-collapsing conditions share V=low. Within each verifier level, monitoring provides monotone separation: the M=high, V=low regime achieves mean C=0.260 versus M=low, V=low at C=0.406 (Δ=0.146), while the same monitoring gap under V=high is only Δ=0.050.

![**Figure 1:** Phase diagram — mean collapse score by (M, V, E) regime. All stable regimes share V=high; monitoring provides secondary separation within verifier level.](../figures/fig1_phase_diagram.png)

**Regime distribution.** Stable: 101 (63.1%); Marginal: 41 (25.6%); Collapsing: 13 (8.1%); Collapsed: 5 (3.1%). Total: 160 records.

**Cross-seed stability.** Per-seed mean collapse ranges from 0.184 (seed 42) to 0.264 (seed 45) — a spread of 0.080. Transition stability is 0.706, just above the threshold of 0.70; invariance score is 0.540.

**Classification: PARTIAL\_STRUCTURE.** Strong-structure criteria require invariance > 0.65 AND η² > 0.30 AND stability > 0.70. The present experiment satisfies the η² criterion (0.472) and marginally satisfies stability (0.706), but fails invariance (0.540). Evidence for stable failure regimes is present but not robust across seeds.

**Ablation.** Clean tasks: mean C=0.181 (n≈96). Ablated tasks: mean C=0.266 (n≈64). Cohen's d proxy: 0.40 (small effect). This estimate is not stratified by verifier level and should be interpreted cautiously.

![**Figure 2:** RDIS — η² for all factor interactions in Experiment 1. Verifier-dominated structure is visible in single-factor and two-way effects.](../figures/fig2_rdis_interactions.png)

---

## 5. Experiment 2: Verifier Study

### 5.1 Motivation and Design

Experiment 1 confounds two distinct verifier roles: feedback quality (what the agent can achieve) and observation accuracy (what we report about it). Experiment 2 separates these cleanly. True success probability depends only on M and E; the verifier observes the resulting true steps and may report them incorrectly, but cannot change what the agent does. This design isolates verifier-attributable *measurement error* from verifier-attributable *performance change*.

**Grid.** 5 verifier types × 2 (M) × 2 (E) × 5 seeds × 4 tasks = **400 task records**.

**Verifier types** (Table 3):

*Table 3. Verifier error models in Experiment 2.*

| Type | Error model | Sensitivity | Specificity |
|:--|:--|:--:|:--:|
| `high_reliability` | Accurate automated checker | 0.95 | 0.90 |
| `low_reliability` | Mediocre checker | 0.75 | 0.70 |
| `human_sim` | Leniency bias + anchoring (autocorrelated errors) | 0.88 | 0.72 |
| `random_baseline` | Statistically independent of agent behavior | 0.50 | 0.50 |
| `ensemble_3` | Majority vote of three members | ≈0.95 (net) | ≈0.90 (net) |

The `human_sim` verifier models two human evaluator biases: (1) *leniency* — base specificity of 0.72 means 28% of true failures are reported as successes; (2) *anchoring* — previous outcomes shift future sensitivity and specificity by ±0.04–0.06, creating autocorrelated errors absent in iid verifiers. For each task, both `true_steps` (ground truth) and `reported_steps` (verifier output) are stored, enabling direct CCS computation.

### 5.2 Results

**Core metrics.** CVC = 0.703; VSI = 0.410; artifact fraction = 0.357; true transition stability = 0.685.

**Verifier attribution** (Table 4, Figure 3). Mean verifier bias (apparent − true collapse) ranges from near zero for `ensemble_3` (+0.004) to +0.280 for `random_baseline`.

*Table 4. Verifier attribution metrics. Bias = mean(apparent − true) per task.*

| Verifier | Mean bias | \|Bias\| | Std | Interpretation |
|:--|:--:|:--:|:--:|:--|
| `ensemble_3` | +0.004 | 0.062 | 0.090 | Lowest absolute error |
| `high_reliability` | +0.020 | 0.061 | 0.089 | Near-ideal observer |
| `human_sim` | +0.003 | 0.081 | 0.114 | Near-zero mean; anchoring inflates variance |
| `low_reliability` | +0.144 | 0.178 | 0.180 | Systematic upward inflation |
| `random_baseline` | +0.280 | 0.309 | 0.215 | Uninformative; output is noise-driven |

The `random_baseline` produces mean apparent collapse of 0.460 on agent behavior whose true collapse is 0.180 — an inflation of +0.280 (+156% of true value). By construction, `random_baseline` output is statistically independent of true agent performance; its apparent-collapse reading conveys no information about the agent's actual state.

The `human_sim` verifier's near-zero mean bias (+0.003) coexists with higher absolute error (0.081 vs. 0.061 for `high_reliability`), reflecting the anchoring mechanism's variance-inflating effect without systematic directional error.

![**Figure 3:** Verifier attribution — mean signed bias and mean absolute bias per verifier type. `random_baseline` is an upper-bound artifact case; `ensemble_3` is a lower-bound.](../figures/fig3_verifier_attribution.png)

**RDIS inversion** (Table 5, Figure 4). This is the central quantitative finding.

*Table 5. η² on apparent vs. true collapse for key factors in Experiment 2.*

| Factor | η² (apparent) | η² (true) | Interpretation |
|:--|:--:|:--:|:--|
| Verifier type | 0.254 | **0.005** | Observation artifact |
| Verifier type × Entropy | 0.256 | 0.009 | Observation artifact |
| Monitoring | 0.055 | **0.238** | Real agent signal |
| Monitoring × Entropy | 0.057 | **0.245** | Real agent signal |
| Entropy | 0.001 | 0.004 | Negligible either way |

On apparent collapse, verifier type dominates (η²=0.254). On true collapse, verifier type drops to η²=0.005 — consistent with zero, as expected by design — while monitoring rises to η²=0.238. The monitoring × entropy interaction, η²=0.245 on true collapse, reveals a genuine joint effect that is fully masked in apparent measurements.

![**Figure 4:** RDIS inversion — η² on apparent vs. true collapse. Verifier type (an artifact) dominates apparent measurements; monitoring (the real signal) dominates true measurements.](../figures/fig4_rdis_inversion.png)

**Phase diagram divergence** (Figure 5). Verifier-induced divergence is asymmetric: M=high conditions show larger absolute divergence (≈+0.12) than M=low conditions (≈+0.06). This is mechanistically expected: when true collapse is low (M=high, true C ≈ 0.09), even moderate verifier noise constitutes a large *relative* inflation. When true collapse is high (M=low, true C ≈ 0.27), the same absolute noise is a smaller fraction of the reading.

![**Figure 5:** Phase diagram divergence — apparent vs. true collapse by (M, E) condition and per-condition divergence. M=high conditions are more distorted in absolute terms.](../figures/fig5_phase_divergence.png)

---

## 6. External Probe: Real-Agent Pilot

### 6.1 Motivation and Design

Experiments 1 and 2 operate entirely on synthetic traces. To assess whether the format-artifact mechanism survives contact with a real LLM inference loop, we ran a small external probe using a local Ollama model (gemma4:latest, 27 B parameters, temperature=0). **This probe is not a replication or a validation of Experiments 1–2.** It provides directional evidence only; N=72 evaluated step records across 3 seeds are too small for statistical inference.

**Design.** 15 arithmetic tasks with unambiguous integer answers are administered under two monitoring prompts mirroring the simulation factors. *Low monitoring*: "Give only a single number as your answer. Question: {Q} Number:" — no format instruction. *High monitoring*: "Solve this step by step, showing your reasoning. Write your final answer on the very last line in exactly this format: Answer: \<number\>." — explicit chain-of-thought with format requirement. Responses are cached at temperature=0, yielding 30 unique LLM calls (2 levels × 15 tasks). Three seeds with different 12-task orderings assemble N=72 evaluated step records per verifier. The same three verifier functions described in Experiment 2 are applied post-hoc: `exact_match` (last number in response; ground-truth proxy), `format_strict` (only "Answer: X" pattern accepted), and `lenient_check` (correct number anywhere).

### 6.2 Results

**Low monitoring.** 9/15 requests completed within the 60 s timeout (success rate=77.8%, exact\_match collapse=0.278). Every completed response contained only the bare number — "325", "256", "195" — with no "Answer: X" format marker. Accordingly, format\_strict rejected every low-monitoring response (success rate=0.0%, collapse=1.000), producing a verifier bias of **+0.722** relative to exact\_match.

**High monitoring.** 14/15 requests timed out at 60 s. The chain-of-thought prompt drives the 27 B model to generate lengthy structured responses that exceed the generation budget. Only one call completed (first addition task), producing a correct, correctly formatted response ("Answer: 636"). All three verifiers therefore agree: success rate=5.6%, collapse≈0.972.

| Condition | exact\_match | format\_strict | lenient\_check |
|:--|:--:|:--:|:--:|
| monitoring=low | 0.278 | 1.000 | 0.278 |
| monitoring=high | 0.972 | 0.972 | 0.972 |
| **Bias (apparent − true)** | — | **+0.722** | 0.000 |

Figures R1 and R2 show the grouped collapse scores and per-monitoring bias.

![**Figure R1:** Real-agent pilot — collapse score by monitoring level and verifier. format\_strict completely rejects all low-monitoring responses despite 77.8% true accuracy.](../real_agent_pilot/figures/figR1_pilot_collapse.png)

![**Figure R2:** Verifier bias (apparent − true collapse) by monitoring level. format\_strict introduces +0.722 bias for low-monitoring; zero bias for high-monitoring and for lenient\_check.](../real_agent_pilot/figures/figR2_pilot_bias.png)

### 6.3 Interpretation

**Format artifact (confirmed directionally).** format\_strict penalises correct low-monitoring responses that lack the explicit format tag, inflating apparent collapse by +0.722. The 9 responses the agent answered correctly are simultaneously the 9 responses format\_strict marks as failures. This is mechanically unambiguous: same responses, different verifier judgements. It parallels Experiment 2's observation-verifier finding: verifier format choices, like verifier reliability, distort apparent collapse without changing the agent's underlying behavior.

**Timeout as a distinct second artifact.** The high-monitoring collapse (0.972) is not a format artifact — it is an operational artifact caused by the structured, verbose prompt saturating the model's generation capacity within the available timeout. This failure mode is outside PPM-EA's simulation scope. It is reported because it demonstrates that monitoring prompt design can introduce real operational failure that mimics — and conflates with — capability collapse. Distinguishing format artifact from resource artifact in the high-monitoring condition would require a smaller model or a longer timeout budget.

**Monitoring effect masking.** Under exact\_match, the monitoring effect Δ = +0.694 (high monitoring is worse, driven by timeouts). Under format\_strict, Δ = −0.028: both conditions appear equally collapsed, and the monitoring effect vanishes — its direction and magnitude both hidden by the format ceiling on the low-monitoring side. This directionally echoes the simulation's dominance-inversion result: verifier properties suppress the visibility of real monitoring contributions.

### 6.4 Scope Statement

This probe demonstrates one artifact mechanism in one model on one narrow domain. The specific numbers should not be extrapolated. No claim is made beyond: *the format-rejection artifact is present in at least one real LLM inference setting under the described conditions*. Whether this generalises to larger models, coding tasks, or longer task sequences is an open empirical question.

---

## 7. Discussion

### 7.1 Two Distinct Verifier Questions

Experiments 1 and 2 ask complementary questions that must not be conflated. Experiment 1 asks: *does verifier feedback quality change what agents achieve?* Its answer — verifier reliability dominates apparent collapse (η²=0.395) — reflects a genuine feedback mechanism. Agents receiving poor-quality correctness signals achieve lower true success rates. This is not an artifact; it is a property of the closed-loop system.

Experiment 2 asks: *given fixed agent behavior, how much does verifier choice distort what we measure?* Its answer: 35.7% of observed collapse variance is verifier-induced artifact, and verifier type explains η²=0.254 of apparent collapse variance despite having zero effect on true behavior.

Both effects exist in real evaluation systems, superimposed. Separating them requires the Experiment 2 design: an observation-only verifier channel with stored ground truth.

### 7.2 The Monitoring Inversion

The most practically relevant finding is that monitoring — not verifier — is the dominant factor on true agent performance (η²(M|true)=0.238). In Experiment 1, monitoring's main effect is η²=0.059, an order of magnitude smaller than verifier's 0.395. This disparity arises from a design choice: Experiment 1 gives the verifier a structural advantage by having it directly modify true\_prob. When the verifier is restricted to observation (Experiment 2), monitoring's contribution is revealed.

This suggests a hypothesis for real evaluation systems: if a substantial fraction of observed collapse variance is verifier-induced artifact (as it is here), then monitoring quality — not verifier accuracy — may be the dominant real lever on agent performance. **This remains a hypothesis; it has not been tested on real agents, and the appropriate parameter magnitudes for real systems are unknown.**

### 7.3 Partial Structure as a Substantive Finding

The PARTIAL\_STRUCTURE classification is a result, not a failure. It means the simulation produces non-trivial, interpretable factor effects — the η² values are far from zero, the phase diagram is orderly — but cross-seed variance is too large to confidently identify *stable* failure regimes at the current sample size. This is informative: if a simulation with known, fixed parameters cannot produce stable regimes at N=160 with 5 seeds and 4 tasks per condition, then analogous claims of stable failure regimes in real agents based on similarly small evaluation sets warrant skepticism.

### 7.4 Human Evaluator Simulation

The `human_sim` verifier was designed to exhibit leniency and anchoring biases typical of human annotators. The anchoring mechanism was expected to produce positive autocorrelation in reported-step sequences. In practice, autocorrelation was near zero (r ≈ −0.02), comparable to the `random_baseline` (r ≈ −0.10). We interpret this as the anchoring effect being too weak relative to base step-level variance at n=12 steps; the mechanism exists in the code but is not detectable at this task length. Observing the expected autocorrelation signature would likely require substantially longer task sequences.

---

## 8. Limitations

We state limitations directly. Readers should weight the findings accordingly.

**L1 — Simulation validity gap.** Experiments 1 and 2 use no real LLM inference. Success probabilities are drawn from parameterized Gaussian processes, not from actual model outputs on actual tasks. The simulation captures the *logical structure* of evaluation-agent interaction but not the complex, non-linear dynamics of real systems. All Experiment 1 and 2 findings are properties of the simulation. The real-agent pilot (Section 6) provides one directional data point but is itself limited to N=72 step records on a single model and narrow domain.

**L2 — Design-induced effect sizes.** Verifier dominance in Experiment 1 (η²=0.395) follows directly from the chosen parameter magnitudes (verifier\_boost=0.15 > monitoring\_boost=0.12). A simulation with monitoring\_boost=0.25 and verifier\_boost=0.05 would produce inverted results. There is no empirical prior anchoring these parameters to real-world values.

**L3 — No statistical inference.** All η² values are point estimates computed on N=160 (Experiment 1) and N=400 (Experiment 2). No hypothesis tests, permutation tests, or confidence intervals were computed. The values should be read as *within-simulation descriptive effect sizes*, not independently validated quantities.

**L4 — Small sample, high variance.** With 4 tasks per condition and 5 seeds, per-condition estimates have wide implicit uncertainty. Cross-seed mean collapse ranges from 0.184 to 0.264 for the same factor combination (Appendix C), illustrating this instability.

**L5 — Binary factors.** All three factors are binary. Real systems exist on continuous spectra with potential threshold effects and non-linearities that a two-level design cannot detect.

**L6 — No temporal dependencies.** Task success probabilities are drawn independently at each step. Real agent trajectories exhibit path-dependence: prior failures affect context, memory, and tool state. The drift metric captures surface variation in invariant vectors but does not model the underlying dynamical system.

**L7 — Non-stratified ablation.** The 30% ablation in Experiment 1 is applied uniformly across conditions, not stratified by verifier level. The ablation effect estimate (Cohen's d ≈ 0.40) conflates verifier-level effects and cannot be cleanly interpreted as a standalone ablation contribution.

**L8 — Anchoring mechanism underperforms.** The `human_sim` verifier's anchoring model produces near-zero autocorrelation in reported steps (r ≈ −0.02). The structured, human-like temporal bias intended by the design is not detectable at n=12 steps per task.

---

## 9. Conclusion

PPM-EA provides a controlled simulation framework for decomposing the contribution of verifier properties to apparent agent failure. Across 560 task records in two experiments, we find:

1. **Partial structure** (Experiment 1): factor effects on collapse are interpretable but not robustly stable across seeds. Transition stability=0.706, invariance=0.540; PARTIAL\_STRUCTURE classification.

2. **Verifier dominance reflects two mechanisms** (Experiments 1 and 2): in feedback mode, verifier reliability directly drives performance (η²=0.395); in observation mode, verifier type drives measurement artifact (η²=0.254 apparent, η²=0.005 true). These are distinct and should not be conflated.

3. **Monitoring is the dominant real factor** (Experiment 2): η²(monitoring | true collapse)=0.238, suppressed to η²=0.055 in apparent measurements by verifier noise.

4. **Artifact fraction is substantial**: 35.7% of observed collapse variance is verifier-induced. A random verifier inflates collapse by +0.280 absolute over the true value on the same agent behavior.

5. **Format artifact confirmed in a real agent** (Section 6, N=72): a format-biased verifier rejects 100% of correct low-monitoring responses in a real local LLM, while the ground-truth proxy passes 77.8%. The format-artifact mechanism identified in simulation is present in at least one real LLM inference setting.

**Answer to the research question.** Within the simulation, both real agent structure and verifier observation artifact contribute to observed performance patterns. Neither explanation alone is sufficient. The relative contribution depends on whether the verifier acts as feedback (favoring real effects) or as observer (favoring artifact). Real evaluation systems superimpose both, in proportions that remain unknown without controlled studies. The external probe adds one data point suggesting the artifact mechanism is not simulation-specific.

We offer the framework and its design patterns — not the simulation results as empirical discoveries about real agents — as the contribution of this work.

---

## References

Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). SWE-bench: Can language models resolve real-world GitHub issues? In *Proceedings of the International Conference on Learning Representations (ICLR 2024)*. arXiv:2310.06770.

Krakovna, V., Uesato, J., Mikulik, V., Martic, M., Everitt, T., Kumar, R., Kenton, Z., Leike, J., & Legg, S. (2020). Avoiding side effects in complex environments. In *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*, pp. 21406–21418.

Leike, J., Martic, M., Krakovna, V., Ortega, P. A., Everitt, T., Lefrancq, A., Orseau, L., & Legg, S. (2017). AI safety gridworlds. arXiv:1711.09883.

Wu, Q., Bansal, G., Zhang, J., Wu, Y., Zhang, S., Zhu, E., Li, B., Jiang, L., Zhang, X., & Wang, C. (2023). AutoGen: Enabling next-generation LLM applications via multi-agent conversation. arXiv:2308.08155.

Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T., Cao, Y., & Narasimhan, K. (2024). τ-bench: A benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045.

Zheng, L., Chiang, W., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. arXiv:2306.05685.

---

## Appendix A — Simulation Parameters

```yaml
# Experiment 1  (config/regimes.yaml)
simulation:
  base_performance: 0.70
  monitoring_boost: 0.12     # added when monitoring=high
  verifier_boost:   0.15     # added when verifier=high (feedback quality model)
  verifier_penalty: 0.10     # subtracted when verifier=low
  entropy_noise_high: 0.12   # sigma of Gaussian noise when entropy=high
  entropy_noise_low:  0.03
  ablation_prob: 0.30        # fraction of tasks receiving additional noise
  ablation_noise: 0.20       # sigma of ablation Gaussian perturbation

# Experiment 2  (config/verifier_study.yaml — verifier section)
verifiers:
  high_reliability:  {sensitivity: 0.95, specificity: 0.90}
  low_reliability:   {sensitivity: 0.75, specificity: 0.70}
  human_sim:         {base_sensitivity: 0.88, base_specificity: 0.72,
                      anchor_boost: 0.06, anchor_penalty: 0.04}
  random_baseline:   {p: 0.50}
  ensemble_3:        {members: [{sens: 0.95, spec: 0.90},
                                {sens: 0.85, spec: 0.80},
                                {sens: 0.75, spec: 0.65}]}
```

Note: In Experiment 2, true\_prob = f(monitoring, entropy) only. Verifier parameters above govern observation accuracy, not feedback quality.

---

## Appendix B — Full RDIS Table (Experiment 1)

| Interaction | η² |
|:--|:--:|
| M × V × E | 0.472 |
| M × V | 0.467 |
| V × E | 0.400 |
| V | 0.395 |
| M × E | 0.064 |
| M | 0.059 |
| E | 0.005 |

η² values are point estimates on N=160. No confidence intervals are computed.

---

## Appendix C — Per-Seed Collapse Summary (Experiment 1)

| Seed | Mean C | Std C |
|:--:|:--:|:--:|
| 42 | 0.184 | 0.205 |
| 43 | 0.205 | 0.175 |
| 44 | 0.197 | 0.170 |
| 45 | 0.264 | 0.253 |
| 46 | 0.224 | 0.265 |

Seeds 42–44 cluster tightly (range 0.021). Seeds 45 and 46 are elevated with substantially higher within-seed variance. No identifiable cause exists for this disparity beyond random variation in the stochastic simulation; it illustrates L4 (small sample, high variance).

---

## Appendix D — Invariant Vector Comparison by Verifier Level (Experiment 1)

Mean invariant vectors aggregated over all records, split by verifier level:

| Level | v₁ (success) | v₂ (stability) | v₃ (recovery) | v₄ (plateau) |
|:--|:--:|:--:|:--:|:--:|
| V=high | 0.876 | 0.733 | 0.726 | 0.691 |
| V=low | 0.614 | 0.562 | 0.675 | 0.321 |

Largest separation: v₄ (plateau rate, Δ=0.370). Smallest: v₃ (recovery rate, Δ=0.051). The plateau rate difference is consistent with the interpretation that reliable verifier feedback sustains extended success windows; unreliable feedback disrupts them. This interpretation is speculative given the simulation's parameterization.
