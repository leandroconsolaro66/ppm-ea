# PPM-EA: Persistent Performance Models — Execution Anchored Drift Analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20778488.svg)](https://doi.org/10.5281/zenodo.20778488)
[![Preprint](https://zenodo.org/badge/DOI/10.5281/zenodo.20778789.svg)](https://doi.org/10.5281/zenodo.20778789)

> **Status: simulation study + directional real-agent pilot.**
> Experiments 1 and 2 are fully simulated (N=160/400 records, binary factors, no LLM inference).
> A small external probe with a real local LLM (N=72 step records) provides directional evidence for
> the central format-artifact finding. Results should be interpreted as a framework demonstration,
> not empirical discovery about deployed models.

> **Do stable failure regimes exist in agents under closed-loop feedback,
> or are observed performance patterns artifacts of the evaluation procedure?**

PPM-EA is a controlled simulation framework for studying **evaluation-induced structure**
in LLM agent performance measurements. It provides quantitative tools to distinguish
genuine agent failure modes from verifier observation artifacts.

### Paper

Camera-ready version: [`paper/paper_camera_ready.md`](paper/paper_camera_ready.md)
Pre-compiled PDF: [`paper/paper_camera_ready.pdf`](paper/paper_camera_ready.pdf) (NeurIPS workshop style, 9 sections)

To regenerate the PDF (requires pandoc + Chrome/Chromium — see [`docs/reproduction.md`](docs/reproduction.md)):
```bash
cd paper
pandoc paper_camera_ready.md -o cr_body.html --standalone --embed-resources --css=cr_style.css
# then print cr_body.html to PDF via Chrome headless
```

To generate all 5 simulation figures (requires matplotlib):
```bash
python figures/generate_figures.py
# Prerequisite: run_experiment.py and run_verifier_study.py must have run first
# Outputs: figures/fig1_phase_diagram.png ... fig5_phase_divergence.png
```

---

## The Problem

Modern LLM agent benchmarks share a structural flaw: the same evaluation scaffold
that *measures* an agent's performance also *defines* what success looks like at
each step. When a verifier decides whether a step succeeded, and that decision feeds
back into what the agent does next, performance measurements become entangled with
the evaluation apparatus' own reliability.

This creates a question that existing benchmarks (SWE-bench, τ-bench, AutoGen evals)
were not designed to answer:

> If an agent appears to collapse into a failure regime, is that collapse **real**
> (agent behavior) or **induced** (verifier noise + monitoring gaps)?

PPM-EA provides a controlled experimental setup to answer it.

---

## Method at a Glance

```
                    EXPERIMENT 1                    EXPERIMENT 2
                   (3-factor grid)               (verifier study)

  monitoring ─┐                          monitoring ─┐
  verifier   ─┼─→ true_prob             entropy    ─┼─→ true_prob ──→ true_steps
  entropy    ─┘                          verifier   ─┘               (ground truth)
                                         (type)          ↓
  ↓                                                  verifier.observe()
  steps (binary sequence)                            ↓
  ↓                                              reported_steps
  collapse_score    ←── RDIS ───────────────────────────╯
  drift             ←── CVC        (apparent vs. true)
  invariants        ←── VSI
                    ←── artifact fraction
```

**Experiment 1** treats verifier reliability as a factor that affects agent performance
(feedback quality model). It finds: *verifier η² = 0.395, the dominant single factor.*

**Experiment 2** treats verifier as an observation channel only — it does not affect
what the agent does, only what we report. It finds:

- **η²(verifier | apparent) = 0.254** → verifier type strongly affects what we observe
- **η²(verifier | true) = 0.005** → verifier does not affect true agent performance (confirmed)
- **η²(monitoring | true) = 0.238** → monitoring is the real dominant factor once artifact is removed
- **Artifact fraction = 35.7%** → over a third of observed variance is verifier-induced

### Core Metrics

| Metric | Definition |
|---|---|
| **Collapse Score** `C ∈ [0,1]` | `0.5 × (1 − success_rate) + 0.5 × sustained_low_rate` |
| **Drift** | Cumulative L1 distance between consecutive invariant vectors |
| **RDIS** | η² (eta-squared) of each factor interaction on collapse variance |
| **CVC** | Cross-Verifier Consistency: agreement across verifier types on apparent collapse |
| **VSI** | Verifier Sensitivity Index: CV of apparent collapse across verifier types per condition |
| **CCS** | Corrected Collapse Score: collapse computed from true steps (verifier-agnostic) |

### Invariant Vector

Each task execution produces a 4-dimensional state vector:

| Dimension | Meaning |
|---|---|
| `v₁` | success rate (mean step success) |
| `v₂` | stability (1 − std of step sequence) |
| `v₃` | recovery rate P(success \| prev failure) |
| `v₄` | plateau rate (fraction of 3-step windows with uniform outcome) |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/leandroconsolaro66/ppm-ea.git
cd ppm-ea

# 2. Install (Python 3.9+, no GPU required)
pip install -r requirements.txt

# 3. Run demo (< 5 seconds)
python demo.py

# 4. Full Experiment 1: 3-factor grid (160 records)
python run_experiment.py
python post_run_report.py

# 5. Full Experiment 2: verifier study (400 records)
python run_verifier_study.py
python verifier_comparison_report.py

# 6. Generate paper figures (requires matplotlib)
python figures/generate_figures.py

# 7. Real-agent pilot (optional — requires Ollama + local model)
cd real_agent_pilot
python run_real_pilot.py --model deepseek-r1:8b   # or: --dry-run
python analysis_real_pilot.py
cd ..
```

See [`docs/reproduction.md`](docs/reproduction.md) for full details and troubleshooting.

**Requirements (simulation):** Python ≥ 3.9 · numpy ≥ 1.24 · pyyaml ≥ 6.0 · No GPU · No internet.
**Requirements (figures):** additionally matplotlib ≥ 3.7.
**Requirements (real-agent pilot):** additionally requests ≥ 2.28 · Ollama running locally.

---

## Demo Output

```
==============================================================
  PPM-EA DEMO — Verifier Artifact Detection
==============================================================
  Agent condition: monitoring=high, entropy=low
  Seeds: [42, 43, 44, 45, 46]  |  Tasks per condition: 4

  Verifier                 apparent  true(CCS)     bias  note
  ------------------------------------------------------------
  ensemble_3                  0.170      0.173   -0.003  majority vote of 3 — best observer
  high_reliability            0.105      0.081   +0.024  accurate automated checker
  human_sim                   0.130      0.099   +0.031  leniency + anchoring bias
  low_reliability             0.290      0.157   +0.132  mediocre checker
  random_baseline             0.495      0.138   +0.358  ignores agent — pure noise

  Key finding:
    random_baseline reports collapse = 0.495
    ensemble_3      reports collapse = 0.170
    true CCS                        = 0.173
    => random verifier inflates collapse by +0.322 (186% over truth)

  Conclusion:
    A poorly chosen verifier can make a high-performing agent
    appear to be in a COLLAPSING regime.
    The agent's behavior did not change. Only the observer did.
==============================================================
```

---

## Project Structure

```
ppm-ea/
├── demo.py                        ← 5-second demo: verifier artifact detection
├── run_experiment.py              ← Experiment 1: 3-factor grid (M × V × E)
├── post_run_report.py             ← 1-page report for Experiment 1
├── run_verifier_study.py          ← Experiment 2: verifier study (5 types)
├── verifier_comparison_report.py  ← Comparison: apparent vs. true collapse
├── requirements.txt
├── LICENSE                        ← MIT
├── CITATION.cff
│
├── core/
│   ├── ppm.py                     ← Persistent Performance Model (invariant tracker)
│   ├── collapse.py                ← Collapse scoring + changepoint detection
│   └── drift_monitor.py           ← Cumulative L1 drift across task sequence
│
├── executor/
│   ├── sandbox_runner.py          ← Simulates tasks (Experiment 1 model)
│   ├── extended_sandbox_runner.py ← Separates true vs. reported steps (Experiment 2)
│   └── verifier_types.py          ← 5 verifier classes with distinct error models
│
├── analysis/
│   ├── regime_analysis.py         ← RDIS, transition stability, classification
│   └── verifier_analysis.py       ← CVC, VSI, CCS, attribution, RDIS decomposition
│
├── config/
│   ├── regimes.yaml               ← Experiment 1 parameters
│   └── verifier_study.yaml        ← Experiment 2 parameters
│
├── paper/
│   ├── paper_camera_ready.md      ← Camera-ready paper (Markdown source)
│   ├── paper_camera_ready.pdf     ← Compiled PDF (pre-built)
│   ├── references.bib             ← BibTeX references
│   └── paper_draft_v1.md          ← Original draft (archive)
│
├── figures/
│   ├── generate_figures.py        ← Generates fig1–fig5 (requires matplotlib)
│   ├── fig1_phase_diagram.png
│   ├── fig2_rdis_interactions.png
│   ├── fig3_verifier_attribution.png
│   ├── fig4_rdis_inversion.png
│   └── fig5_phase_divergence.png
│
├── real_agent_pilot/              ← External probe: real LLM experiment
│   ├── run_real_pilot.py          ← 30 LLM calls, 3 verifiers, 3 seeds
│   ├── analysis_real_pilot.py     ← Report + figR1/figR2
│   ├── config.yaml                ← Tasks, prompts, verifier definitions
│   ├── README.md
│   ├── figures/
│   │   ├── figR1_pilot_collapse.png
│   │   └── figR2_pilot_bias.png
│   └── logs/                      ← Generated on run (gitignored)
│       └── pilot_results.json
│
├── docs/
│   ├── methodology.md             ← Technical pipeline description
│   ├── reproduction.md            ← Step-by-step reproduction guide
│   └── limitations.md             ← Full limitations inventory
│
└── logs/                          ← Generated on run (gitignored)
    ├── results.json               ← Experiment 1 output (160 records)
    └── verifier_study_results.json ← Experiment 2 output (400 records)
```

---

## Experiments

### Experiment 1 — Three-Factor Grid

**Design:** 2³ factorial × 5 seeds × 4 tasks × 12 steps = **160 records**

| Factor | Levels | Simulation effect on true probability |
|---|---|---|
| Monitoring intensity | `low` / `high` | +0.12 |
| Verifier reliability | `high` / `low` | +0.15 / −0.10 |
| Prompt entropy | `low` / `high` | noise σ = 0.03 / 0.12 |

**Model:** verifier affects the agent's actual success probability (feedback quality).

### Experiment 2 — Verifier Study

**Design:** 5 verifier types × 2 (M) × 2 (E) × 5 seeds × 4 tasks = **400 records**

| Verifier type | Error model | sens / spec |
|---|---|---|
| `high_reliability` | Accurate automated checker | 0.95 / 0.90 |
| `low_reliability` | Mediocre checker | 0.75 / 0.70 |
| `human_sim` | Leniency bias + anchoring (autocorrelated errors) | 0.88 / 0.72 |
| `random_baseline` | Ignores agent entirely | 0.50 / 0.50 |
| `ensemble_3` | Majority vote: high + medium + low | ensemble |

**Model:** verifier is an observation channel only. `true_prob = f(monitoring, entropy)`.
The verifier cannot change what the agent does, only what we report.

---

## Results

### Experiment 1 Results

```
Classification      : PARTIAL_STRUCTURE
RDIS dominant       : monitoring × verifier × entropy  (η² = 0.472)
Invariance score    : 0.540
Transition stability: 0.706
Ablation sensitivity: 0.404  (Cohen's d proxy)
Global collapse mean: 0.215
```

**Factor main effects (η²):**

| Factor | η² | Mean collapse (level A) | Mean collapse (level B) |
|---|---|---|---|
| Verifier | **0.395** | high: 0.080 ± 0.090 | low: 0.350 ± 0.219 |
| Monitoring | 0.060 | low: 0.267 ± 0.233 | high: 0.162 ± 0.181 |
| Entropy | 0.005 | low: 0.200 ± 0.202 | high: 0.230 ± 0.227 |

**Phase diagram (mean collapse ± std across 5 seeds × 4 tasks):**

| Regime | Mean C | Label |
|---|---|---|
| M=high, V=high, E=low | 0.043 ± 0.051 | Stable |
| M=high, V=high, E=high | 0.060 ± 0.077 | Stable |
| M=low, V=high, E=low | 0.093 ± 0.085 | Stable |
| M=low, V=high, E=high | 0.122 ± 0.113 | Stable |
| M=high, V=low, E=low | 0.260 ± 0.166 | Marginal |
| M=high, V=low, E=high | 0.287 ± 0.214 | Marginal |
| M=low, V=low, E=low | 0.406 ± 0.208 | Collapsing |
| M=low, V=low, E=high | 0.448 ± 0.224 | Collapsing |

### Experiment 2 Results — Verifier Artifact Decomposition

```
Cross-Verifier Consistency (CVC)  : 0.703
Verifier Sensitivity Index (VSI)  : 0.410
Artifact Fraction                 : 0.357
True Transition Stability         : 0.685
Mean verifier bias                : +0.091  (verifiers collectively inflate collapse)
```

**RDIS inversion — the central finding:**

| Factor | η² on apparent collapse | η² on true collapse (CCS) | Verdict |
|---|---|---|---|
| `verifier_type` | 0.254 | **0.005** | ARTIFACT |
| `verifier_type × entropy` | 0.255 | 0.009 | ARTIFACT |
| `monitoring` | 0.055 | **0.238** | REAL |
| `monitoring × entropy` | 0.057 | **0.245** | REAL |
| `entropy` | 0.001 | 0.004 | negligible |

**Verifier attribution (mean bias = apparent − true collapse):**

| Verifier | Mean bias | |bias| | Interpretation |
|---|---|---|---|
| `ensemble_3` | +0.004 | 0.062 | Lowest absolute error |
| `high_reliability` | +0.020 | 0.061 | Near-ideal baseline |
| `human_sim` | +0.003 | 0.081 | Near-zero mean bias; structured error variance |
| `low_reliability` | +0.144 | 0.178 | Systematic upward inflation |
| `random_baseline` | +0.280 | 0.309 | 186% over truth in best-case condition |

**Key inversion:** Verifier was the dominant factor in Experiment 1 (η²=0.395) because
it was modeled as affecting agent feedback. When isolated to observation only (Experiment 2),
verifier dominance drops to η²=0.005 on true collapse, while **monitoring becomes the
dominant real factor (η²=0.238)**. The apparent dominance of verifier in Experiment 1
reflects a real feedback effect, not a pure artifact — but it also masks the monitoring signal.

### Real-Agent Pilot Results (External Probe)

A small external probe with a local LLM (gemma4:latest, 27B, N=72 step records)
tested whether the format-artifact mechanism survives real LLM inference.

| Condition | exact\_match (true proxy) | format\_strict (format-biased) | lenient\_check |
|:--|:--:|:--:|:--:|
| monitoring=low | 0.278 | **1.000** | 0.278 |
| monitoring=high | 0.972 | 0.972 | 0.972 |
| Bias (apparent − true) | — | **+0.722** | 0.000 |

The format-strict verifier rejected **100% of correct low-monitoring responses** (those
lacking the "Answer: X" format tag) while exact\_match passed 77.8%. This directly
confirms the simulation's central mechanism in a real inference loop.

> **Scope:** N=72 is too small for statistical inference. Single model, narrow domain.
> Results are directional only. See Section 6 of the paper and `docs/limitations.md`.

---

## Tuning the Experiments

All parameters are in `config/`. No code changes required.

```yaml
# config/regimes.yaml — Experiment 1
simulation:
  base_performance: 0.70      # agent base success probability
  monitoring_boost: 0.12      # effect of high monitoring
  verifier_boost: 0.15        # effect of reliable verifier feedback
  verifier_penalty: 0.10
  entropy_noise_high: 0.12    # std of Gaussian noise on success prob (high entropy)
  entropy_noise_low: 0.03
  ablation_prob: 0.30         # fraction of tasks receiving verifier noise injection

# config/verifier_study.yaml — Experiment 2
verifiers:
  human_sim:
    base_sensitivity: 0.88
    base_specificity: 0.72    # leniency: misses ~28% of failures
    anchor_boost: 0.06        # anchoring: optimism after reported success
    anchor_penalty: 0.04      # anchoring: stringency after reported failure
```

To scale up (more seeds, tasks, steps), modify:

```yaml
seeds: [42, 43, 44, 45, 46, 47, 48]   # add more seeds
tasks_per_regime: 8                     # double task count
steps_per_task: 24                      # double steps per task
```

---

## Limitations

**This is a simulation study, not an experiment with real LLM agents.** Every finding
is a property of the simulation's parameterization, not an empirical discovery about
deployed models. In particular:

1. **Simulation validity gap.** No LLM inference occurs. Success probabilities are
   drawn from parameterized distributions. The framework captures the *structure* of
   the experimental question but not the complex dynamics of real agent systems.

2. **Design-induced dominance.** The finding that verifier dominates Experiment 1
   (η²=0.395) reflects the chosen parameter magnitudes (boost=0.15 > monitoring=0.12).
   Different parameters produce different dominant factors.

3. **No statistical significance testing.** All η² values are point estimates.
   N=160 (Exp 1) and N=400 (Exp 2) are too small for reliable hypothesis testing.
   Bootstrap confidence intervals are not computed.

4. **Binary factors only.** Monitoring, entropy, and verifier reliability are
   all binary. Real systems exist on continuous spectra with potential non-linearities.

5. **No temporal dependencies.** Task success probabilities are independently drawn.
   Real agent trajectories exhibit path-dependence (memory, tool state, context).

6. **Non-stratified ablation.** The 30% ablation in Experiment 1 is not stratified
   by verifier level, confounding the ablation estimate with the verifier main effect.

7. **Human-sim autocorrelation.** The anchoring model in `human_sim` produces
   near-zero autocorrelation (r = −0.02) in practice, weaker than expected from the
   design. The structured bias exists but is small relative to the base error variance.

8. **Limited real-agent validation.** The external probe (Section 6 of the paper)
   adds directional evidence from N=72 step records on one model and one domain.
   This is insufficient for validation. Framework validity for real agent dynamics
   requires replication on actual benchmarks (SWE-bench, τ-bench).

See [`docs/limitations.md`](docs/limitations.md) for the full limitations inventory (L1–L9).

---

## Citation

If you use PPM-EA or build on its methodology, please cite:

```bibtex
@software{ppm_ea_2026,
  author    = {Consolaro, Leandro},
  title     = {{PPM-EA}: Persistent Performance Models for Failure Regime
               Analysis in Simulated {LLM} Agents},
  year      = {2026},
  doi       = {10.5281/zenodo.20778488},
  url       = {https://github.com/leandroconsolaro66/ppm-ea},
  note      = {NeurIPS Workshop on Evaluating Evaluations of Language Models}
}
```

**Zenodo DOI (software):** https://doi.org/10.5281/zenodo.20778488
**Preprint (paper):** https://doi.org/10.5281/zenodo.20778789

See also `CITATION.cff` for machine-readable metadata.

---

## Support the Project

PPM-EA is independent research and open-source software maintained without institutional funding.
If you find the framework, paper, or methodology useful, contributions of any size help sustain the work.

**PayPal:** [leandroconsolaro15@gmail.com](https://paypal.me/leandroconsolaro15)
_(Works internationally and from Brazil. Any amount appreciated.)_

GitHub Sponsors and Ko-fi links will be added here once the profile is set up — see [`outreach/support_options.md`](outreach/support_options.md) for the full plan.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Documentation

| Document | Contents |
|:--|:--|
| [`docs/reproduction.md`](docs/reproduction.md) | Step-by-step reproduction guide for all experiments |
| [`docs/methodology.md`](docs/methodology.md) | Technical description of metrics, pipeline, and verifier models |
| [`docs/limitations.md`](docs/limitations.md) | Full limitations inventory (L1–L9) |
| [`paper/paper_camera_ready.pdf`](paper/paper_camera_ready.pdf) | Full paper (9 sections, NeurIPS workshop style) |
| [`real_agent_pilot/README.md`](real_agent_pilot/README.md) | Real-agent pilot: design, requirements, expected output |

---

## Contributing

Issues and pull requests are welcome. When contributing:

- Do not add dependencies beyond `numpy` and `pyyaml`.
- All new metrics must be derivable from the existing `records` structure in
  `logs/results.json` or `logs/verifier_study_results.json`.
- Results reported in issues or PRs should include the full config used
  (paste `config/regimes.yaml` or `config/verifier_study.yaml`).
- Claim only what the simulation supports. Mark speculative extensions clearly.
