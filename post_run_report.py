#!/usr/bin/env python3
"""
PPM-EA Post-Run Report
Generates a 1-page scientific summary from logs/results.json.

Usage:
    cd ppm_ea
    python post_run_report.py
"""

import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

LOG_PATH = Path(__file__).parent / "logs" / "results.json"

W = 66  # page width


def bar(value: float, width: int = 22) -> str:
    filled = int(np.clip(value, 0, 1) * width)
    return "[" + "█" * filled + "░" * (width - filled) + f"] {value:.3f}"


def section(title: str):
    print(f"\n  {title}")
    print("  " + "─" * (W - 2))


def load() -> dict:
    if not LOG_PATH.exists():
        raise FileNotFoundError(
            f"No results at {LOG_PATH}. Run run_experiment.py first."
        )
    with open(LOG_PATH) as f:
        return json.load(f)


def report():
    data = load()
    s = data["summary"]
    records = data["records"]

    inv_score = s["invariance_score"]
    t_stab = s["transition_stability"]
    rdis = s["rdis"]
    abl_sens = s["ablation_sensitivity"]
    classification = s["classification"]
    phase = s["phase_diagram"]

    # Per-regime collapse stats
    regime_stats: dict = defaultdict(list)
    for rec in records:
        key = f"M={rec['monitoring']} V={rec['verifier']} E={rec['entropy']}"
        regime_stats[key].append(rec["collapse_score"])

    sorted_regimes = sorted(
        [(k, float(np.mean(v)), float(np.std(v))) for k, v in regime_stats.items()],
        key=lambda x: x[1],
    )

    ablated = [r["collapse_score"] for r in records if r.get("ablation_applied")]
    clean = [r["collapse_score"] for r in records if not r.get("ablation_applied")]
    drifts = [r["drift"] for r in records if r["drift"] > 0]

    # Global changepoints across full collapse sequence
    all_collapses = [r["collapse_score"] for r in records]
    n_cp = 0
    for i in range(3, len(all_collapses) - 3):
        before = np.mean(all_collapses[max(0, i - 3):i])
        after = np.mean(all_collapses[i:min(len(all_collapses), i + 3)])
        if abs(after - before) > 0.30:
            n_cp += 1

    # ── Header ────────────────────────────────────────────────────────
    print()
    print("╔" + "═" * W + "╗")
    print("║" + " PPM-EA  ·  Post-Run Report ".center(W) + "║")
    print("║" + " Persistent Performance Model – Execution Anchored Drift ".center(W) + "║")
    print("╚" + "═" * W + "╝")

    # ── Setup ─────────────────────────────────────────────────────────
    section("EXPERIMENTAL SETUP")
    print(f"  Factors       : Monitoring × Verifier × Entropy  (2³ = 8 regimes)")
    print(f"  Seeds         : 5  (42–46)")
    print(f"  Tasks/regime  : 4   Steps/task : 12")
    print(f"  Total records : {s['total_records']}   Conditions : {s['total_conditions']}")
    print(f"  Ablation      : ~30% of tasks receive randomised verifier noise")

    # ── Core metrics ──────────────────────────────────────────────────
    section("CORE METRICS")
    print(f"  Invariance Score     : {bar(inv_score)}")
    print(f"  Transition Stability : {bar(t_stab)}")
    print(f"  RDIS (dominant η²)   : {bar(rdis['dominant_score'])}")
    print(f"  Global Collapse Mean : {s['global_collapse_mean']:.3f}")
    print(f"  Global Drift Mean    : {s['global_drift_mean']:.4f}")
    print(f"  Ablation Sensitivity : {abl_sens:.3f}  (Cohen's d proxy)")

    # ── RDIS breakdown ────────────────────────────────────────────────
    section("RDIS — REGIME DOMINANT INTERACTION SCORES  (η² proxy)")
    print(f"  Dominant interaction: {rdis['dominant_interaction']}")
    print()
    for interaction, score in sorted(rdis["all_scores"].items(), key=lambda x: -x[1]):
        filled = int(score * 18)
        bstr = "█" * filled + "░" * (18 - filled)
        print(f"    {interaction:<28} [{bstr}]  {score:.4f}")

    # ── Phase diagram ─────────────────────────────────────────────────
    section("PHASE DIAGRAM — Mean Collapse Score by Regime")
    for regime, mean_c, std_c in sorted_regimes:
        filled = int(mean_c * 22)
        bstr = "█" * filled + "░" * (22 - filled)
        tag = ""
        if mean_c < 0.25:
            tag = "  ← STABLE"
        elif mean_c > 0.65:
            tag = "  ← COLLAPSED"
        print(f"  {regime:<32} [{bstr}]  {mean_c:.3f}±{std_c:.3f}{tag}")

    # ── Ablation ──────────────────────────────────────────────────────
    section("ABLATION ANALYSIS  (verifier noise ~30%)")
    if ablated and clean:
        print(f"  Clean tasks   mean collapse : {np.mean(clean):.3f}  (n={len(clean)})")
        print(f"  Ablated tasks mean collapse : {np.mean(ablated):.3f}  (n={len(ablated)})")
        print(f"  Effect size (Cohen's d)     : {abl_sens:.3f}", end="  ")
        if abl_sens < 0.2:
            print("[negligible]")
        elif abl_sens < 0.5:
            print("[small]")
        elif abl_sens < 0.8:
            print("[medium]")
        else:
            print("[large]")

    # ── Drift & changepoints ──────────────────────────────────────────
    section("DRIFT & CHANGEPOINT SUMMARY")
    if drifts:
        print(f"  Mean step drift    : {np.mean(drifts):.4f}")
        print(f"  Max step drift     : {np.max(drifts):.4f}")
        pct = 100 * np.mean(np.array(drifts) > 0.05)
        print(f"  Drift > 0.05 (%)   : {pct:.1f}%")
    print(f"  Global changepoints: {n_cp}")

    # ── Classification ────────────────────────────────────────────────
    syms = {
        "STRONG_STRUCTURE": "✓✓✓",
        "PARTIAL_STRUCTURE": "✓✓·",
        "WEAK_OR_ARTIFACT": "···",
    }
    descs = {
        "STRONG_STRUCTURE":  "Stable failure regimes confirmed. Interaction effects are real.",
        "PARTIAL_STRUCTURE": "Mixed evidence. Partial structure detected across conditions.",
        "WEAK_OR_ARTIFACT":  "No reliable structure. Results likely evaluation artifact.",
    }

    print()
    print("╔" + "═" * W + "╗")
    sym = syms.get(classification, "?")
    print("║" + f"  CLASSIFICATION:  {classification}  {sym}".ljust(W) + "║")
    print("║" + f"  {descs.get(classification, '')}".ljust(W) + "║")
    print("╚" + "═" * W + "╝")

    # ── Research question ─────────────────────────────────────────────
    section("RESEARCH QUESTION")
    print('  Q: "Do stable failure regimes exist in agents under closed-loop')
    print('      feedback, or is everything an artifact of evaluation?"')
    print()

    if classification == "STRONG_STRUCTURE":
        print(f"  A: Evidence SUPPORTS stable failure regimes.")
        print(f"     Dominant interaction [{rdis['dominant_interaction']}]")
        print(f"     explains {rdis['dominant_score']*100:.1f}% of collapse variance (η²={rdis['dominant_score']:.3f}).")
        print(f"     Transition stability ({t_stab:.3f}) confirms cross-seed reproducibility.")
        print(f"     Conclusion: structure is REAL, not artifact.")
    elif classification == "PARTIAL_STRUCTURE":
        print(f"  A: PARTIAL evidence for stable regimes.")
        print(f"     Some factor effects detected but inconsistent across seeds")
        print(f"     (stability={t_stab:.3f}). RDIS={rdis['dominant_score']:.3f}.")
        print(f"     Conclusion: cannot rule out evaluation artifact. More runs needed.")
    else:
        print(f"  A: Evidence does NOT support stable failure regimes.")
        print(f"     High variance across seeds (stability={t_stab:.3f}),")
        print(f"     weak RDIS signal ({rdis['dominant_score']:.3f}).")
        print(f"     Conclusion: results are likely EVALUATION ARTIFACT.")

    print()
    print(f"  Full log: {LOG_PATH}")
    print()


if __name__ == "__main__":
    report()
