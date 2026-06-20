# PPM-EA Real-Agent Pilot

> A micro-experiment that tests whether the PPM-EA simulation's central finding — verifier choice distorts apparent collapse — holds in a setting with a real local LLM.

This is deliberately **small and honest**: N = 3 seeds × 2 monitoring levels × 12 steps = 72 LLM-evaluated step records. No statistical inference is performed. Results are treated as a directional pilot, not a replication.

---

## What it tests

The same agent (Ollama LLM) answers 12 arithmetic tasks per condition. Three verifiers observe the same responses and report success/failure differently:

| Verifier | Behavior | Expected artifact |
|---|---|---|
| `exact_match` | Parses last number; accepts if correct | Minimal — ground-truth proxy |
| `format_strict` | Only accepts `"Answer: X"` format + correct value | Inflates monitoring effect (high-monitoring prompt requests the format; low does not) |
| `lenient_check` | Accepts if correct number appears anywhere in response | May produce false positives |

The key question: does `format_strict` show a **larger monitoring effect** than `exact_match` (the true effect), and in the same direction as the PPM-EA simulation?

---

## Requirements

- Python ≥ 3.9
- `pip install requests pyyaml matplotlib`
- [Ollama](https://ollama.com) running locally (`ollama serve`)
- At least one model pulled: `ollama pull gemma4` or `ollama pull deepseek-r1:8b`

---

## How to run

```bash
cd ppm_ea/real_agent_pilot

# Run the experiment (~2–5 min, 30 Ollama calls)
python run_real_pilot.py

# Or specify a model explicitly
python run_real_pilot.py --model deepseek-r1:8b

# Run analysis and generate figures
python analysis_real_pilot.py
```

### Dry run (no Ollama needed)

```bash
python run_real_pilot.py --dry-run
python analysis_real_pilot.py
```

This uses deterministic mock responses that demonstrate the expected verifier artifact. Useful for testing the analysis pipeline.

---

## Expected output

```
Phase 1 — Generating LLM responses ...
  [ 1/30] low   / add_01     2.1s  ( 3%)
  ...
  Done in 87.3s.

  RESULTS SUMMARY
  ─────────────────────────────────────────
  Condition           exact_match  format_strict  lenient_check
  monitoring=low          0.XXX          0.XXX          0.XXX
  monitoring=high         0.XXX          0.XXX          0.XXX

  Verifier bias (apparent − true collapse):
    format_strict  monitoring=low:   bias=+0.XXX
    format_strict  monitoring=high:  bias=+0.XXX
```

Figures are saved to `real_agent_pilot/figures/`.

---

## Limitations (be explicit about these when using in paper)

1. **N=72 step records** — too small for statistical inference.
2. **No permutation tests or confidence intervals** — results are point estimates.
3. **Tasks are arithmetic** — narrow domain; results may not generalise to code or reasoning tasks.
4. **Temperature=0** — reproducible but may miss real variance in LLM behaviour.
5. **Format artifact is partially designed-in** — the `format_strict` verifier is deliberately biased toward high-monitoring responses. This is by design (to demonstrate the artifact), but it means the result is not fully independent of the experiment design.
6. **Timeout confound** — both gemma4 (27B, 60 s timeout) and deepseek-r1:8b (8B, 120 s timeout) timed out heavily in the high-monitoring condition, which generates longer chain-of-thought outputs. The high-monitoring collapse reflects resource exhaustion as much as genuine capability limitations.
7. **Cross-model confirmation (directional only)** — deepseek-r1:8b was also tested (see `logs/pilot_results.json` comments). It also showed `format_strict=1.000` for low monitoring (bias=+0.389), confirming the format-rejection mechanism is not gemma4-specific. Results are in `pilot_results_gemma4.json` (gemma4) and the overwritten `pilot_results.json` (deepseek). The canonical paper results use gemma4.

---

## Files

```
real_agent_pilot/
├── run_real_pilot.py       ← Main experiment runner (30 LLM calls)
├── analysis_real_pilot.py  ← Analysis + figures
├── config.yaml             ← Tasks, prompts, verifier configs
├── README.md               ← This file
├── figures/
│   ├── figR1_pilot_collapse.png   ← Collapse by monitoring × verifier
│   └── figR2_pilot_bias.png       ← Verifier bias per monitoring level
└── logs/
    └── pilot_results.json         ← Generated on run
```
