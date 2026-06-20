# Release Notes — v1.0.0

**Release date:** 2026-06-20
**Tag:** `v1.0.0`

---

## Initial Public Release

PPM-EA is released publicly as a research artefact and reproducible simulation framework.
This is the first public version. No prior public releases exist.

---

## What's Included

### Simulation Framework (Experiments 1 and 2)

- **Experiment 1** — 3-factor factorial grid: 2³ conditions × 5 seeds × 4 tasks × 12 steps = 160 task records
  - Verifier reliability is the dominant single factor on apparent collapse (η² = 0.395)
  - Three-way interaction (M × V × E) explains η² = 0.472 of collapse variance
  - Classification: PARTIAL\_STRUCTURE (stability=0.706, invariance=0.540)

- **Experiment 2** — Verifier study: 5 verifier types × 2 (M) × 2 (E) × 5 seeds × 4 tasks = 400 task records
  - 35.7% of observed collapse variance is verifier-induced artifact
  - Dominance inversion: monitoring rises to η²=0.238 (true collapse) when verifier is observation-only
  - Random verifier inflates apparent collapse by +0.280 over ground truth

### External Probe — Real-Agent Pilot

- Local Ollama LLM (gemma4:latest, 27B, temperature=0)
- 15 arithmetic tasks × 2 monitoring levels × 30 LLM calls → N=72 evaluated step records
- Format-strict verifier rejects 100% of correct low-monitoring responses (bias = +0.722)
- Directional confirmation of format-artifact mechanism in real inference loop

### Paper

- Camera-ready NeurIPS workshop paper, 9 sections
- Includes Sections 1–6 (Introduction, Background, Framework, Exp 1, Exp 2, External Probe) + Discussion, Limitations, Conclusion
- Pre-compiled PDF included (`paper/paper_camera_ready.pdf`)

### Documentation

- `docs/reproduction.md` — step-by-step reproduction guide
- `docs/methodology.md` — technical description of all metrics
- `docs/limitations.md` — full limitations inventory (L1–L9)
- `docs/publication_plan.md` — plan for DOI, arXiv, Zenodo

---

## Known Limitations

1. Simulation results are properties of the parameterization, not empirical discoveries about real LLMs
2. No statistical significance tests or confidence intervals are computed
3. Real-agent pilot: N=72 is too small for inference; single model, narrow domain
4. High-monitoring timeout confound in the pilot: 60 s limit causes operational failures in 27B model

Full inventory: `docs/limitations.md`

---

## Files Changed Since Development

This is the initial public release. All files were developed and refined before this release.
Key development history:

- Framework simulation code: core simulation pipeline
- Experiment 1 + 2: multi-factor factorial design and verifier study
- Paper: camera-ready pass — corrected 2 citations (SWE-bench, τ-bench), removed 2 unverifiable references
- External probe: real-agent pilot designed, implemented, and run on local Ollama
- Documentation: docs/, outreach/ added
- ETAPA 1–4: incremental improvement from initial framework to publication-ready artefact

---

## How to Cite

```bibtex
@software{ppm_ea_2026,
  title     = {{PPM-EA}: Persistent Performance Models for Failure Regime
               Analysis in Simulated {LLM} Agents},
  year      = {2026},
  url       = {https://github.com/leandroconsolaro66/ppm-ea},
  note      = {NeurIPS Workshop on Evaluating Evaluations of Language Models}
}
```

DOI will be added after Zenodo integration — see `docs/publication_plan.md`.
