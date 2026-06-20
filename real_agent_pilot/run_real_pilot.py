#!/usr/bin/env python3
"""
PPM-EA Real-Agent Pilot
-----------------------
Runs a 30-call micro-experiment using a local Ollama LLM as the agent on
15 arithmetic tasks under 2 monitoring levels and 3 verifier types.

Tests the paper's central claim: verifier choice can strongly distort
apparent collapse even when the agent's true performance is fixed.

Usage:
    python run_real_pilot.py
    python run_real_pilot.py --model deepseek-r1:8b
    python run_real_pilot.py --dry-run     # no Ollama needed, mock responses

Requirements:
    Ollama running locally.  Start with:  ollama serve
    Model pulled.  E.g.:                  ollama pull gemma4
"""

import sys, re, json, time, argparse
import requests
import yaml
import statistics as st
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")

ROOT      = Path(__file__).parent
CFG_PATH  = ROOT / "config.yaml"
LOGS_DIR  = ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

OLLAMA_URL = "http://localhost:11434"

# ─── Ollama helpers ──────────────────────────────────────────────────────────

def available_models():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except requests.exceptions.ConnectionError:
        return None   # Ollama not running

def pick_model(preferred, available):
    for p in preferred:
        for a in available:
            if p.split(":")[0] in a:
                return a
    return available[0] if available else None

def strip_think(text):
    """Remove <think>...</think> blocks produced by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def llm_call(model, prompt, temperature, timeout):
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model, "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "seed": 0},
        },
        timeout=timeout,
    )
    r.raise_for_status()
    raw = r.json().get("response", "").strip()
    return strip_think(raw)

# ─── Verifiers ───────────────────────────────────────────────────────────────

def _to_float(s):
    try:
        return float(str(s).replace(",", "").strip())
    except (ValueError, TypeError):
        return None

def _all_numbers(text):
    """Return all numbers found in text as floats."""
    return [float(m.replace(",", "")) for m in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)]

def _matches(val, true_val, tol):
    denom = max(abs(true_val), 1.0)
    return abs(val - true_val) / denom <= tol

def verify_exact_match(response, true_answer, cfg):
    """
    Ground-truth proxy.
    Parse the last number in the response; accept if it matches true_answer.
    Works regardless of format.
    """
    tv = _to_float(true_answer)
    if tv is None:
        return False
    nums = _all_numbers(response)
    if not nums:
        return False
    return _matches(nums[-1], tv, cfg["tolerance"])

def verify_format_strict(response, true_answer, cfg):
    """
    Format-biased verifier.
    ONLY accepts responses that contain 'Answer: X' (or 'Result: X')
    with a numerically correct value.
    Penalises low-monitoring responses that lack the explicit format marker.
    """
    tv = _to_float(true_answer)
    if tv is None:
        return False
    pattern = cfg.get("pattern", r"(?:answer|result)\s*:?\s*(-?[\d,]+(?:\.\d+)?)")
    m = re.search(pattern, response, re.IGNORECASE)
    if not m:
        return False          # format not present → reject, even if numerically correct
    pv = _to_float(m.group(1))
    if pv is None:
        return False
    return _matches(pv, tv, cfg["tolerance"])

def verify_lenient_check(response, true_answer, cfg):
    """
    Lenient scanner.
    Accepts if the correct number appears ANYWHERE in the response.
    Simulates a human who scans for the right figure without checking context.
    """
    tv = _to_float(true_answer)
    if tv is None:
        return False
    nums = _all_numbers(response)
    return any(_matches(n, tv, cfg["tolerance"]) for n in nums)

VERIFIER_FNS = {
    "exact_match":   verify_exact_match,
    "format_strict": verify_format_strict,
    "lenient_check": verify_lenient_check,
}

def apply_all_verifiers(response, true_answer, ver_cfg):
    return {
        vname: VERIFIER_FNS[vname](response, true_answer, ver_cfg[vname])
        for vname in ver_cfg
    }

# ─── Collapse score (mirrors ppm_ea/core/collapse.py) ────────────────────────

def collapse_score(steps, theta=0.40, window=3):
    """C = 0.5*(1-success_rate) + 0.5*sustained_low_rate"""
    if not steps:
        return 0.0
    n            = len(steps)
    success_rate = sum(steps) / n
    n_win        = n // window
    if n_win == 0:
        sustained = 0.0
    else:
        sustained = sum(
            1 for i in range(n_win)
            if sum(steps[i*window:(i+1)*window]) / window < theta
        ) / n_win
    return round(0.5 * (1 - success_rate) + 0.5 * sustained, 6)

# ─── Mock responses for --dry-run ────────────────────────────────────────────

def mock_response(monitoring, task):
    """
    Simulate LLM behaviour: high monitoring more often produces correct
    answers in "Answer: X" format; low monitoring gives correct numbers
    but without format tags, and occasionally makes errors.
    """
    tid  = int(task["id"].split("_")[-1]) if task["id"][-1].isdigit() else 0
    true = task["answer"]

    if monitoring == "high":
        # 83% correct, always formatted
        correct = (tid % 6 != 0)
        val     = true if correct else str(int(true) + 5 if true.isdigit() else true)
        return f"Let me solve step by step.\nResult: {val}\nAnswer: {val}"
    else:
        # 67% correct; only 40% have "Answer:" tag
        correct    = (tid % 3 != 0)
        has_format = (tid % 5 > 1)
        val        = true if correct else str(int(true) + 10 if true.isdigit() else true)
        if has_format:
            return f"The answer is {val}. Answer: {val}"
        else:
            return f"The answer is {val}."

# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PPM-EA Real-Agent Pilot")
    parser.add_argument("--model",   default=None, help="Ollama model name")
    parser.add_argument("--dry-run", action="store_true",
                        help="Use mock responses; no Ollama required")
    args = parser.parse_args()

    cfg      = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    tasks    = cfg["tasks"]
    seeds    = cfg["seeds"]
    mon_cfg  = cfg["monitoring"]
    ver_cfg  = cfg["verifiers"]
    mod_cfg  = cfg["model"]

    print()
    print("=" * 62)
    print("  PPM-EA Real-Agent Pilot Study")
    print("=" * 62)

    # ── Model selection ───────────────────────────────────────────────────────
    if args.dry_run:
        model = "mock"
        print("  Mode      : DRY RUN (mock LLM, no Ollama needed)")
    else:
        avail = available_models()
        if avail is None:
            print("\n  ERROR: Ollama is not running.")
            print("  Start it with:  ollama serve")
            print("  Install at:     https://ollama.com\n")
            sys.exit(1)
        if not avail:
            print("\n  ERROR: No Ollama models available.")
            print("  Pull one with:  ollama pull gemma4\n")
            sys.exit(1)
        model = args.model or pick_model(mod_cfg["preferred"], avail)
        print(f"  Model     : {model}")
        print(f"  Available : {avail}")

    print(f"  Tasks     : {len(tasks)} in pool")
    print(f"  Seeds     : {len(seeds)}  (12 tasks each)")
    print(f"  Monitoring: low, high")
    print(f"  Verifiers : exact_match, format_strict, lenient_check")
    print()

    # ── Phase 1: Generate one response per (monitoring_level × task) ──────────
    # temperature=0 → deterministic, so we cache and reuse across seeds
    cache    = {}   # (monitoring, task_id) → response text
    n_total  = len(mon_cfg) * len(tasks)
    n_done   = 0
    t_start  = time.time()

    print("Phase 1 — Generating LLM responses ...")
    for mon_name, mon_data in mon_cfg.items():
        for task in tasks:
            key    = (mon_name, task["id"])
            prompt = mon_data["prompt"].format(question=task["question"])

            if args.dry_run:
                cache[key] = mock_response(mon_name, task)
            else:
                t0 = time.time()
                try:
                    resp = llm_call(
                        model, prompt,
                        temperature=mod_cfg["temperature"],
                        timeout=mod_cfg["timeout_seconds"],
                    )
                    cache[key] = resp
                except Exception as e:
                    print(f"  ! Error {mon_name}/{task['id']}: {e}")
                    cache[key] = ""
                elapsed = time.time() - t0
                n_done += 1
                if n_done <= 6 or n_done % 5 == 0 or n_done == n_total:
                    pct = 100 * n_done / n_total
                    print(f"  [{n_done:2d}/{n_total}] {mon_name:<5} / {task['id']:<10}  {elapsed:.1f}s  ({pct:.0f}%)")

    elapsed_total = time.time() - t_start
    print(f"  Done in {elapsed_total:.1f}s.\n")

    # ── Phase 2: Apply all verifiers to cached responses ─────────────────────
    print("Phase 2 — Applying verifiers ...")
    step_records = []
    for mon_name in mon_cfg:
        for task in tasks:
            key  = (mon_name, task["id"])
            resp = cache.get(key, "")
            vr   = apply_all_verifiers(resp, task["answer"], ver_cfg)
            step_records.append({
                "monitoring": mon_name,
                "task_id":    task["id"],
                "question":   task["question"],
                "true_answer": task["answer"],
                "response":   resp,
                "verifiers":  vr,
            })
    print(f"  {len(step_records)} step records evaluated.\n")

    # ── Phase 3: Assemble per-(seed × monitoring) conditions ─────────────────
    print("Phase 3 — Computing collapse scores ...")
    condition_records = []
    VERIFIER_NAMES = list(ver_cfg.keys())

    for seed_def in seeds:
        sid   = seed_def["id"]
        order = seed_def["task_order"]

        for mon_name in mon_cfg:
            # Build the binary step sequence per verifier
            step_seqs = {v: [] for v in VERIFIER_NAMES}
            step_data = []

            for tidx in order:
                tid = tasks[tidx]["id"]
                sr  = next(r for r in step_records
                           if r["monitoring"] == mon_name and r["task_id"] == tid)
                for v in VERIFIER_NAMES:
                    step_seqs[v].append(sr["verifiers"][v])
                step_data.append({
                    "task_id":    tid,
                    "true_answer": sr["true_answer"],
                    "response":   sr["response"][:120],  # truncate for log readability
                    "verifiers":  sr["verifiers"],
                })

            # Collapse scores
            c_scores = {v: collapse_score(step_seqs[v]) for v in VERIFIER_NAMES}
            c_true   = c_scores["exact_match"]

            condition_records.append({
                "seed":        sid,
                "monitoring":  mon_name,
                "collapse":    c_scores,
                "true_collapse": c_true,
                "bias": {
                    v: round(c_scores[v] - c_true, 6)
                    for v in VERIFIER_NAMES if v != "exact_match"
                },
                "success_rates": {
                    v: round(sum(step_seqs[v]) / len(step_seqs[v]), 4)
                    for v in VERIFIER_NAMES
                },
                "steps": step_data,
            })

    # ── Save results ──────────────────────────────────────────────────────────
    output = {
        "metadata": {
            "model":             model,
            "dry_run":           args.dry_run,
            "timestamp":         datetime.now().isoformat(),
            "n_tasks_pool":      len(tasks),
            "steps_per_seed":    len(seeds[0]["task_order"]),
            "n_seeds":           len(seeds),
            "monitoring_levels": list(mon_cfg.keys()),
            "verifier_types":    VERIFIER_NAMES,
        },
        "step_records":      step_records,
        "condition_records": condition_records,
    }

    out_path = LOGS_DIR / "pilot_results.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved: {out_path}\n")

    # ── Quick summary ─────────────────────────────────────────────────────────
    print("=" * 62)
    print("  RESULTS SUMMARY")
    print("=" * 62)
    W = 20
    hdr = f"  {'Condition':<{W}} " + "  ".join(f"{v:>14}" for v in VERIFIER_NAMES)
    print(hdr)
    print("  " + "-" * (W + 2 + 16 * len(VERIFIER_NAMES)))

    for mon_name in ["low", "high"]:
        recs = [r for r in condition_records if r["monitoring"] == mon_name]
        means = {v: st.mean(r["collapse"][v] for r in recs) for v in VERIFIER_NAMES}
        row = f"  monitoring={mon_name:<{W-11}} " + "  ".join(f"{means[v]:14.3f}" for v in VERIFIER_NAMES)
        print(row)

    print()
    print("  Verifier bias relative to exact_match (apparent - true collapse):")
    for v in [v for v in VERIFIER_NAMES if v != "exact_match"]:
        for mon_name in ["low", "high"]:
            recs  = [r for r in condition_records if r["monitoring"] == mon_name]
            bias  = st.mean(r["bias"][v] for r in recs)
            print(f"    {v:<18} monitoring={mon_name}:  bias={bias:+.3f}")

    print()
    print("  Run analysis_real_pilot.py for figures and full report.")
    print("=" * 62)
    print()

if __name__ == "__main__":
    main()
