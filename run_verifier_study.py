#!/usr/bin/env python3
"""
PPM-EA Verifier Study
Separates agent structure (A) from verifier-induced artifact (B).

Experimental design:
  5 verifier types × 2 monitoring × 2 entropy × 5 seeds = 100 conditions
  × 4 tasks = 400 records

Each record stores BOTH true_steps and reported_steps, enabling direct
comparison of collapse computed from agent ground truth vs. verifier observation.

Usage:
    cd ppm_ea
    python run_verifier_study.py
"""

import sys
import json
import time
import yaml
import itertools
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

from core.ppm import PPM
from core.collapse import CollapseDetector
from executor.extended_sandbox_runner import ExtendedSandboxRunner
from analysis.verifier_analysis import (
    compute_cvc,
    compute_vsi,
    compute_ccs_summary,
    compute_verifier_attribution,
    compute_rdis_decomposed,
    compute_phase_diagrams,
    compute_true_transition_stability,
    compute_artifact_fraction,
)

CONFIG_PATH = Path(__file__).parent / "config" / "verifier_study.yaml"
LOG_PATH    = Path(__file__).parent / "logs"  / "verifier_study_results.json"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_grid(config: dict):
    """All combinations of verifier_type × monitoring × entropy × seed."""
    return list(itertools.product(
        config["verifier_types"],
        config["factors"]["monitoring"],
        config["factors"]["entropy"],
        config["seeds"],
    ))


def run_verifier_study():
    config = load_config()
    grid   = build_grid(config)

    tasks_per_condition = config.get("tasks_per_condition", 4)
    cp_delta  = config["thresholds"].get("changepoint_delta", 0.30)
    cp_window = config["thresholds"].get("changepoint_window", 3)
    col_thresh = config["thresholds"].get("collapse_threshold", 0.40)

    all_records: list = []
    all_true_histories: list = []

    print("=" * 68)
    print("  PPM-EA Verifier Study")
    print(f"  Grid: {len(grid)} conditions × {tasks_per_condition} tasks = "
          f"{len(grid) * tasks_per_condition} records")
    print(f"  Verifier types: {config['verifier_types']}")
    print(f"  Factors: monitoring × entropy  |  Seeds: {config['seeds']}")
    print("=" * 68)

    t0 = time.time()

    for idx, (verifier_type, monitoring, entropy, seed) in enumerate(grid):

        ppm_true     = PPM(seed=seed)
        ppm_reported = PPM(seed=seed + 1000)
        collapse_det = CollapseDetector(window=cp_window, threshold=col_thresh)
        runner       = ExtendedSandboxRunner(config, seed=seed)

        true_collapse_series: list = []

        for task_id in range(tasks_per_condition):
            result = runner.run_task(monitoring, entropy, verifier_type, task_id)

            # Invariant vectors from BOTH channels
            true_inv     = ppm_true.update(result["true_steps"])
            reported_inv = ppm_reported.update(result["reported_steps"])

            # Drift on true invariants
            true_hist = ppm_true.get_history()
            true_drift = 0.0
            if len(true_hist) >= 2:
                true_drift = float(np.abs(true_hist[-1] - true_hist[-2]).mean())

            true_collapse_series.append(result["true_collapse"])

            all_records.append({
                "condition_id":           idx,
                "monitoring":             monitoring,
                "entropy":                entropy,
                "verifier_type":          verifier_type,
                "seed":                   seed,
                "task_id":                task_id,
                # Step sequences
                "true_steps":             result["true_steps"],
                "reported_steps":         result["reported_steps"],
                # Scalar metrics
                "true_success_rate":      result["true_success_rate"],
                "reported_success_rate":  result["reported_success_rate"],
                "true_prob":              result["true_prob"],
                "true_collapse":          result["true_collapse"],
                "apparent_collapse":      result["apparent_collapse"],
                "verifier_bias":          result["verifier_bias"],
                "true_drift":             true_drift,
                # Invariant vectors
                "true_invariants":        true_inv.tolist(),
                "reported_invariants":    reported_inv.tolist(),
                # Labels
                "true_regime_label":      collapse_det.regime_label(result["true_collapse"]),
                "apparent_regime_label":  collapse_det.regime_label(result["apparent_collapse"]),
            })

        all_true_histories.append(ppm_true.get_history())

        if (idx + 1) % 20 == 0 or idx == len(grid) - 1:
            elapsed = time.time() - t0
            mean_bias = np.mean([
                r["verifier_bias"]
                for r in all_records
                if r["verifier_type"] == verifier_type
            ])
            print(f"  [{idx+1:>3}/{len(grid)}]  {verifier_type:<20}  "
                  f"M={monitoring} E={entropy} S={seed}  "
                  f"bias={mean_bias:+.3f}  t={elapsed:.1f}s")

    # ── Analysis ──────────────────────────────────────────────────────
    print("\n  Running verifier analysis...")

    cvc          = compute_cvc(all_records)
    vsi_result   = compute_vsi(all_records)
    ccs_summary  = compute_ccs_summary(all_records)
    attribution  = compute_verifier_attribution(all_records)
    rdis_decomp  = compute_rdis_decomposed(all_records)
    phase_diags  = compute_phase_diagrams(all_records)
    true_stab    = compute_true_transition_stability(all_records)
    artifact_frac = compute_artifact_fraction(all_records)

    summary = {
        "experiment":              "PPM-EA-VerifierStudy",
        "total_conditions":        len(grid),
        "total_records":           len(all_records),
        "verifier_types":          config["verifier_types"],
        # Core separation metrics
        "cvc":                     cvc,
        "vsi":                     vsi_result["global_vsi"],
        "artifact_fraction":       artifact_frac,
        "true_transition_stability": true_stab,
        # Collapse distributions
        "ccs_summary":             ccs_summary,
        # Per-verifier systematic bias
        "verifier_attribution":    attribution,
        # RDIS on both channels
        "rdis_decomposed":         rdis_decomp,
        # Phase diagrams
        "phase_diagrams":          phase_diags,
        "vsi_per_condition":       vsi_result["per_condition"],
        "elapsed_seconds":         round(time.time() - t0, 3),
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w") as f:
        json.dump({"summary": summary, "records": all_records}, f, indent=2)

    # ── Console summary ───────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(f"  DONE -- {len(all_records)} records saved to {LOG_PATH}")
    print()
    print(f"  Cross-Verifier Consistency (CVC)  : {cvc:.4f}")
    print(f"  Verifier Sensitivity Index (VSI)  : {vsi_result['global_vsi']:.4f}")
    print(f"  Artifact Fraction                 : {artifact_frac:.4f}")
    print(f"  True Transition Stability         : {true_stab:.4f}")
    print()
    print(f"  Collapse  (true):     {ccs_summary['true_collapse_mean']:.4f} "
          f"± {ccs_summary['true_collapse_std']:.4f}")
    print(f"  Collapse  (apparent): {ccs_summary['apparent_collapse_mean']:.4f} "
          f"± {ccs_summary['apparent_collapse_std']:.4f}")
    print(f"  Mean verifier bias:   {ccs_summary['mean_verifier_bias']:+.4f}")
    print()
    print("  Attribution (mean bias per verifier):")
    for vtype, attr in sorted(attribution.items(), key=lambda x: x[1]["mean_bias"]):
        print(f"    {vtype:<22}  bias={attr['mean_bias']:+.4f}  "
              f"|bias|={attr['abs_mean']:.4f}")
    print()
    print("  η²(verifier_type): "
          f"apparent={rdis_decomp['apparent'].get('verifier_type', 0):.4f}  "
          f"true={rdis_decomp['true'].get('verifier_type', 0):.4f}")
    print("  η²(monitoring):    "
          f"apparent={rdis_decomp['apparent'].get('monitoring', 0):.4f}  "
          f"true={rdis_decomp['true'].get('monitoring', 0):.4f}")
    print("  η²(entropy):       "
          f"apparent={rdis_decomp['apparent'].get('entropy', 0):.4f}  "
          f"true={rdis_decomp['true'].get('entropy', 0):.4f}")
    print()
    print("  Run:  python verifier_comparison_report.py")
    print("=" * 68)


if __name__ == "__main__":
    run_verifier_study()
