# X / Twitter Post — English (Thread)

> **Format:** Thread of 4 posts. Post 1 is the hook/main post. Posts 2–4 add detail.
> Replace `[LINK]` with your GitHub URL before posting.

---

## Post 1 — Main hook (fits 280 chars)

```
Releasing PPM-EA: a controlled simulation framework for studying how verifier choice distorts LLM agent performance measurement.

Simple question: if an agent appears to collapse, is it the agent — or the evaluator?

Code + paper + real-agent pilot → [LINK]

🧵 1/4
```

---

## Post 2 — What it does

```
PPM-EA runs two simulation experiments:

Exp 1 (3-factor grid, 160 records): verifier reliability is the dominant collapse factor (η²=0.395), not monitoring

Exp 2 (verifier study, 400 records): 35.7% of observed collapse variance is verifier artifact — not agent behavior

🧵 2/4
```

---

## Post 3 — The real-agent pilot

```
To check whether the mechanism works on a real LLM:

Small pilot with a local Ollama model (N=72 step records).

Format-biased verifier rejected 100% of correct low-monitoring responses.
Ground-truth proxy passed 77.8%.

Same responses. Different verifier. Opposite conclusions.

🧵 3/4
```

---

## Post 4 — What's in the repo

```
The repo includes:
→ full simulation pipeline (runs in <15s, no GPU)
→ 5 verifier models with distinct error profiles
→ camera-ready paper (PDF)
→ real-agent pilot scripts (Ollama)
→ step-by-step reproduction guide

MIT license. All results are pre-generated.

[LINK]

🧵 4/4
```

---

> **Note on tone:** These posts describe what the project does without overstating it.
> The simulation finding is not claimed to be an empirical discovery about real agents.
> Keep the "35.7%" and "100%" numbers as-is — they are accurate for the simulation scope stated.
