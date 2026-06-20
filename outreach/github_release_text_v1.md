# GitHub Release Text — v1.0.0

> Copy-paste this into the GitHub Release description when creating v1.0.0.
> Tag name: `v1.0.0`
> Release title: `PPM-EA v1.0.0 — Initial Public Release`

---

## Release Description (Markdown, paste into GitHub)

```markdown
## PPM-EA v1.0.0 — Initial Public Release

**PPM-EA** (Persistent Performance Model — Execution Anchored Drift Analysis) is a controlled simulation framework for studying how verifier choice and monitoring intensity interact to produce apparent performance collapse in LLM agent evaluations.

### What's in this release

- **Experiment 1** — 3-factor factorial grid (2³ × 5 seeds × 4 tasks = 160 records): verifier, monitoring, entropy
- **Experiment 2** — Verifier study (5 types × 400 records): apparent vs. true collapse decomposition
- **External probe** — Real-agent pilot (30 LLM calls via Ollama, N=72 evaluated step records)
- **Paper** — Camera-ready NeurIPS workshop paper (9 sections, pre-compiled PDF)
- **Figures** — 5 simulation figures + 2 pilot figures (pre-generated)
- **Docs** — Reproduction guide, methodology reference, limitations inventory

### Key findings (simulation)

- Verifier reliability is the dominant single factor on apparent collapse in a feedback model (η²=0.395)
- 35.7% of observed collapse variance is verifier-induced artifact (Experiment 2)
- Monitoring is the dominant real factor once verifier is isolated to observation-only (η²=0.238 on true collapse)
- Format-biased verifier rejected 100% of correct low-monitoring responses in the real-agent pilot

### How to reproduce

```bash
pip install numpy pyyaml matplotlib
python run_experiment.py && python post_run_report.py
python run_verifier_study.py && python verifier_comparison_report.py
python figures/generate_figures.py
```

Full guide: [`docs/reproduction.md`](docs/reproduction.md)

### Notes

- All simulation results are deterministic (seeded). Reproduced results will be numerically identical.
- The real-agent pilot requires a local Ollama instance and takes ~15–30 minutes.
- The paper PDF is pre-built and does not need to be recompiled.

### License

MIT — see [LICENSE](LICENSE)
```

---

## Attached files to upload with the release

When creating the GitHub release, attach these files manually:

| File | Why |
|:--|:--|
| `paper/paper_camera_ready.pdf` | Paper as a standalone download |
| (optional) `logs/results.json` | Pre-generated Experiment 1 results |
| (optional) `logs/verifier_study_results.json` | Pre-generated Experiment 2 results |

> GitHub automatically attaches a `Source code (zip)` and `Source code (tar.gz)` — you don't need to create those manually.
