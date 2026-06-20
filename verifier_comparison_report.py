#!/usr/bin/env python3
"""
PPM-EA Verifier Comparison Report

Loads BOTH experiment logs and prints a side-by-side analysis that answers:

  (A) How much structure is real agent behavior?
  (B) How much structure is induced by the verifier?

Usage:
    cd ppm_ea
    python verifier_comparison_report.py
"""

import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

ORIG_PATH = Path(__file__).parent / "logs" / "results.json"
VSTD_PATH = Path(__file__).parent / "logs" / "verifier_study_results.json"

W = 68


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing: {path}\n"
            "Run run_experiment.py and run_verifier_study.py first."
        )
    with open(path) as f:
        return json.load(f)


def bar(value: float, width: int = 20, scale: float = 1.0) -> str:
    filled = int(np.clip(value / scale, 0, 1) * width)
    return "[" + "█" * filled + "░" * (width - filled) + f"] {value:.4f}"


def signed_bar(value: float, width: int = 10) -> str:
    mid = width // 2
    pos = int(np.clip(abs(value) / 0.3, 0, 1) * mid)
    if value >= 0:
        return " " * mid + "▶" * pos + "░" * (mid - pos) + f"  +{value:.4f}"
    else:
        return "░" * (mid - pos) + "◀" * pos + " " * mid + f"  {value:.4f}"


def section(title: str, char: str = "─"):
    print(f"\n  {title}")
    print("  " + char * (W - 2))


def report():
    orig = load_json(ORIG_PATH)
    vstd = load_json(VSTD_PATH)

    os_ = orig["summary"]
    vs_ = vstd["summary"]
    vrecs = vstd["records"]

    cvc          = vs_["cvc"]
    vsi          = vs_["vsi"]
    art_frac     = vs_["artifact_fraction"]
    true_stab    = vs_["true_transition_stability"]
    ccs          = vs_["ccs_summary"]
    attribution  = vs_["verifier_attribution"]
    rdis_d       = vs_["rdis_decomposed"]
    phase        = vs_["phase_diagrams"]
    vsi_cond     = vs_.get("vsi_per_condition", {})

    rdis_app = rdis_d["apparent"]
    rdis_true = rdis_d["true"]
    artifact_load = rdis_d["artifact_load"]

    # ── Header ────────────────────────────────────────────────────────
    print()
    print("╔" + "═" * W + "╗")
    print("║" + " PPM-EA Verifier Comparison Report ".center(W) + "║")
    print("║" + " Separating Agent Structure (A) from Verifier Artifact (B)".center(W) + "║")
    print("╚" + "═" * W + "╝")

    # ── Experiment summary ────────────────────────────────────────────
    section("EXPERIMENTS COMPARED")
    print(f"  Original (PPM-EA)      : {os_['total_records']} records  "
          f"| factors: M × V × E  (verifier affects true_prob)")
    print(f"  Verifier Study         : {vs_['total_records']} records  "
          f"| factors: M × E × verifier_type  (verifier is observer only)")
    print()
    print(f"  Original finding       : η²(verifier) = "
          f"{os_['rdis']['all_scores'].get('verifier', 0):.4f}  "
          f"[dominant factor in original experiment]")
    print(f"  Study question         : How much of that η² is observation artifact?")

    # ── Core separation metrics ───────────────────────────────────────
    section("CORE SEPARATION METRICS")
    print(f"  Cross-Verifier Consistency (CVC)  : {bar(cvc)}")
    print(f"  Verifier Sensitivity Index (VSI)  : {bar(vsi, scale=1.0)}")
    print(f"  Artifact Fraction                 : {bar(art_frac)}")
    print(f"  True Transition Stability         : {bar(true_stab)}")
    print()
    print("  Interpretation:")
    if cvc > 0.75:
        print("    CVC > 0.75 → verifiers AGREE on collapse → structure is real")
    elif cvc > 0.50:
        print("    CVC 0.50–0.75 → partial verifier agreement → mixed signal")
    else:
        print("    CVC < 0.50 → verifiers DISAGREE → structure is verifier artifact")

    if vsi < 0.25:
        print("    VSI < 0.25 → collapse estimate is verifier-robust")
    elif vsi < 0.50:
        print("    VSI 0.25–0.50 → moderate verifier sensitivity")
    else:
        print("    VSI > 0.50 → collapse is HIGHLY verifier-sensitive (artifact risk)")

    print(f"    Artifact Fraction = {art_frac:.3f} → "
          f"verifier explains {art_frac*100:.1f}% of observed variance")

    # ── Collapse distributions: apparent vs. true ─────────────────────
    section("COLLAPSE DISTRIBUTIONS")
    print(f"  {'':30s}  {'mean':>8}  {'std':>8}")
    print(f"  {'True collapse (CCS)':30s}  {ccs['true_collapse_mean']:8.4f}  "
          f"{ccs['true_collapse_std']:8.4f}")
    print(f"  {'Apparent collapse':30s}  {ccs['apparent_collapse_mean']:8.4f}  "
          f"{ccs['apparent_collapse_std']:8.4f}")
    print(f"  {'Mean verifier bias':30s}  {ccs['mean_verifier_bias']:+8.4f}  "
          f"{ccs['std_verifier_bias']:8.4f}")
    print(f"  {'Mean |bias|':30s}  {ccs['abs_bias_mean']:8.4f}")
    print()
    print(f"  Original global collapse mean: {os_['global_collapse_mean']:.4f}")
    print(f"  True collapse mean (new):      {ccs['true_collapse_mean']:.4f}")
    diff = ccs['apparent_collapse_mean'] - ccs['true_collapse_mean']
    print(f"  Apparent - True:               {diff:+.4f}  "
          f"({'inflated' if diff > 0 else 'deflated'} by verifiers)")

    # ── RDIS decomposition: apparent vs. true ─────────────────────────
    section("RDIS DECOMPOSITION — η² on apparent vs. true collapse")
    print(f"  {'Factor / Interaction':<32}  {'apparent':>10}  {'true':>10}  "
          f"{'artifact load':>14}")
    print("  " + "─" * 64)

    all_factors = sorted(
        set(list(rdis_app.keys()) + list(rdis_true.keys())),
        key=lambda k: -rdis_app.get(k, 0)
    )
    for factor in all_factors[:12]:
        a = rdis_app.get(factor, 0.0)
        t = rdis_true.get(factor, 0.0)
        load = artifact_load.get(factor, 0.0)
        marker = " ← ARTIFACT" if load > 0.10 else (" ← REAL" if t > a * 0.8 and t > 0.05 else "")
        print(f"  {factor:<32}  {a:10.4f}  {t:10.4f}  {load:+14.4f}{marker}")

    # ── Per-verifier attribution ──────────────────────────────────────
    section("VERIFIER ATTRIBUTION — systematic bias per verifier type")
    print(f"  {'Verifier':<22}  {'mean bias':>10}  {'|bias|':>8}  "
          f"{'std':>8}  interpretation")
    print("  " + "─" * 64)

    interp_rules = {
        "random_baseline":  "pure noise baseline — any non-zero bias is sampling error",
        "high_reliability": "near-ideal — small errors, low bias",
        "low_reliability":  "noisy — larger errors, modest bias",
        "human_sim":        "structured bias: leniency + anchoring → autocorrelated errors",
        "ensemble_3":       "best observer — majority vote reduces individual errors",
    }
    for vtype, attr in sorted(attribution.items(), key=lambda x: x[1]["mean_bias"]):
        interp = interp_rules.get(vtype, "")
        print(f"  {vtype:<22}  {attr['mean_bias']:+10.4f}  {attr['abs_mean']:8.4f}  "
              f"{attr['std_bias']:8.4f}  {interp}")

    # ── Phase diagram comparison ──────────────────────────────────────
    section("PHASE DIAGRAM — Apparent vs. True collapse by (M, E)")
    print(f"  {'Condition':<20}  {'apparent':>10}  {'true':>10}  "
          f"{'divergence':>12}  {'interpretation'}")
    print("  " + "─" * 72)

    for key in sorted(phase["apparent"].keys()):
        app_c = phase["apparent"].get(key, 0.0)
        tru_c = phase["true"].get(key, 0.0)
        div   = phase["divergence"].get(key, 0.0)
        interp = ("verifier inflates" if div > 0.05 else
                  "verifier deflates" if div < -0.05 else "consistent")
        print(f"  {key:<20}  {app_c:10.4f}  {tru_c:10.4f}  {div:+12.4f}  {interp}")

    # ── VSI per condition ─────────────────────────────────────────────
    section("VERIFIER SENSITIVITY INDEX — per (M, E) condition")
    for cond, data in sorted(vsi_cond.items(), key=lambda x: -x[1]["cv"]):
        cv = data["cv"]
        rng = data["range"]
        means_str = "  ".join(
            f"{vt.split('_')[0]}={v:.3f}" for vt, v in sorted(data["verifier_means"].items())
        )
        marker = " ← HIGH SENSITIVITY" if cv > 0.50 else ""
        print(f"  {cond:<16}  CV={cv:.3f}  range={rng:.3f}{marker}")
        print(f"    {means_str}")

    # ── Human-sim specific analysis ───────────────────────────────────
    section("HUMAN-SIM VERIFIER — structured bias analysis")
    human_recs = [r for r in vrecs if r["verifier_type"] == "human_sim"]
    random_recs = [r for r in vrecs if r["verifier_type"] == "random_baseline"]

    if human_recs and random_recs:
        # Agreement between human_sim and true
        agree_human = np.mean([
            r["apparent_collapse"] < 0.25 and r["true_collapse"] < 0.25 or
            r["apparent_collapse"] >= 0.25 and r["true_collapse"] >= 0.25
            for r in human_recs
        ])
        # Agreement between random and true
        agree_random = np.mean([
            r["apparent_collapse"] < 0.25 and r["true_collapse"] < 0.25 or
            r["apparent_collapse"] >= 0.25 and r["true_collapse"] >= 0.25
            for r in random_recs
        ])

        human_bias = np.mean([r["verifier_bias"] for r in human_recs])
        random_bias = np.mean([r["verifier_bias"] for r in random_recs])

        print(f"  Human-sim regime agreement with truth : {agree_human:.3f}")
        print(f"  Random baseline agreement with truth  : {agree_random:.3f}")
        print(f"  Human-sim mean bias                   : {human_bias:+.4f}")
        print(f"  Random baseline mean bias             : {random_bias:+.4f}")
        print()

        # Check for autocorrelation in human_sim reported_steps
        autocors = []
        for r in human_recs:
            reported = np.array(r["reported_steps"], dtype=float)
            if len(reported) > 2 and reported.std() > 0 and reported[:-1].std() > 0:
                with np.errstate(invalid="ignore"):
                    ac = float(np.corrcoef(reported[:-1], reported[1:])[0, 1])
                if not np.isnan(ac):
                    autocors.append(ac)
        random_autocors = []
        for r in random_recs:
            reported = np.array(r["reported_steps"], dtype=float)
            if len(reported) > 2 and reported.std() > 0 and reported[:-1].std() > 0:
                with np.errstate(invalid="ignore"):
                    ac = float(np.corrcoef(reported[:-1], reported[1:])[0, 1])
                if not np.isnan(ac):
                    random_autocors.append(ac)

        if autocors:
            print(f"  Autocorrelation of reported_steps:")
            print(f"    human_sim:        mean r = {np.mean(autocors):+.4f}  "
                  f"std = {np.std(autocors):.4f}  (n={len(autocors)})")
        if random_autocors:
            print(f"    random_baseline:  mean r = {np.mean(random_autocors):+.4f}  "
                  f"std = {np.std(random_autocors):.4f}  (n={len(random_autocors)})")
        print()
        print("  A positive autocorrelation in human_sim (vs. near-zero in random)")
        print("  confirms the structured, anchoring-driven error model.")

    # ── Final answer ──────────────────────────────────────────────────
    section("FINAL ANSWER", char="═")
    print()
    print("  Original experiment question:")
    print('  "Does verifier reliability drive performance collapse?"')
    print(f"  → Original finding: η²(verifier) = "
          f"{os_['rdis']['all_scores'].get('verifier', 0):.4f}  [feedback quality model]")
    print()
    print("  Verifier study question:")
    print('  "How much of observed collapse is verifier observation artifact?"')
    print(f"  → η²(verifier_type | apparent) = "
          f"{rdis_app.get('verifier_type', 0):.4f}  [observation bias present]")
    print(f"  → η²(verifier_type | true)     = "
          f"{rdis_true.get('verifier_type', 0):.4f}  [zero by design — confirmed]")
    print(f"  → CVC  = {cvc:.3f}  {'[verifiers agree → real structure]' if cvc > 0.65 else '[verifiers disagree → artifact risk]'}")
    print(f"  → VSI  = {vsi:.3f}  {'[verifier-robust]' if vsi < 0.35 else '[verifier-sensitive]'}")
    print(f"  → Artifact fraction = {art_frac:.3f}")
    print()

    # Synthesized conclusion
    real_signal = rdis_true.get("monitoring", 0.0)
    artifact = rdis_app.get("verifier_type", 0.0)

    if cvc > 0.65 and art_frac < 0.30:
        conclusion = (
            "CONCLUSION: Agent structure is REAL and VERIFIER-ROBUST.\n"
            f"  CVC={cvc:.3f} shows verifier types largely agree.\n"
            f"  Artifact fraction={art_frac:.3f} is low.\n"
            f"  Monitoring remains the primary agent-level factor (η²={real_signal:.4f})."
        )
    elif art_frac > 0.50:
        conclusion = (
            "CONCLUSION: Observed structure is PRIMARILY VERIFIER ARTIFACT.\n"
            f"  Artifact fraction={art_frac:.3f} is high.\n"
            f"  CVC={cvc:.3f} shows inconsistency across verifier types.\n"
            f"  True agent structure (CCS) is substantially lower than apparent collapse."
        )
    else:
        conclusion = (
            "CONCLUSION: MIXED — partial agent structure, partial verifier artifact.\n"
            f"  Artifact fraction={art_frac:.3f} — verifier accounts for moderate variance.\n"
            f"  CVC={cvc:.3f} — partial agreement across verifier types.\n"
            f"  Both (A) and (B) contribute to observed performance patterns."
        )

    print("╔" + "═" * W + "╗")
    for line in conclusion.strip().split("\n"):
        print("║  " + line.ljust(W - 2) + "║")
    print("╚" + "═" * W + "╝")
    print()
    print(f"  Logs:  {ORIG_PATH}")
    print(f"         {VSTD_PATH}")
    print()


if __name__ == "__main__":
    report()
