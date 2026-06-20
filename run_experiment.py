#!/usr/bin/env python3
"""
PPM-EA: Persistent Performance Model – Execution Anchored Drift Analysis
Main experiment runner.

Usage:
    cd ppm_ea
    python run_experiment.py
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
from core.drift_monitor import DriftMonitor
from core.collapse import CollapseDetector
from executor.sandbox_runner import SandboxRunner
from analysis.regime_analysis import (
    compute_rdis,
    compute_transition_stability,
    compute_invariance_score,
    compute_ablation_sensitivity,
    classify_structure,
)

CONFIG_PATH = Path(__file__).parent / "config" / "regimes.yaml"
LOG_PATH = Path(__file__).parent / "logs" / "results.json"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_grid(config: dict):
    f = config["factors"]
    return list(itertools.product(
        f["monitoring"],
        f["verifier"],
        f["entropy"],
        config["seeds"],
    ))


def run_experiment():
    config = load_config()
    grid = build_grid(config)

    tasks_per_regime = config.get("tasks_per_regime", 4)
    cp_delta = config["thresholds"].get("changepoint_delta", 0.30)
    cp_window = config["thresholds"].get("changepoint_window", 3)
    collapse_thresh = config["thresholds"].get("collapse_threshold", 0.40)

    all_records: list = []
    all_invariant_histories: list = []

    print("=" * 64)
    print("  PPM-EA Experiment")
    print(f"  Grid: {len(grid)} conditions × {tasks_per_regime} tasks")
    print(f"  Factors: monitoring × verifier × entropy  |  Seeds: {config['seeds']}")
    print("=" * 64)

    t0 = time.time()

    for idx, (monitoring, verifier, entropy, seed) in enumerate(grid):
        ppm = PPM(seed=seed)
        drift_monitor = DriftMonitor()
        collapse_det = CollapseDetector(window=cp_window, threshold=collapse_thresh)
        runner = SandboxRunner(config, seed=seed)

        collapse_series: list = []

        for task_id in range(tasks_per_regime):
            result = runner.run_task(monitoring, verifier, entropy, task_id)
            steps = result["steps"]

            invariants = ppm.update(steps)
            collapse = collapse_det.score(steps)
            collapse_series.append(collapse)

            history = ppm.get_history()
            drift = 0.0
            if len(history) >= 2:
                drift = float(np.abs(history[-1] - history[-2]).mean())

            all_records.append({
                "condition_id": idx,
                "monitoring": monitoring,
                "verifier": verifier,
                "entropy": entropy,
                "seed": seed,
                "task_id": task_id,
                "steps": steps,
                "success_rate": result["success_rate"],
                "collapse_score": collapse,
                "drift": drift,
                "ablation_applied": result["ablation_applied"],
                "effective_prob": result["effective_prob"],
                "invariants": invariants.tolist(),
                "regime_label": collapse_det.regime_label(collapse),
            })

        # Changepoints in this condition's collapse sequence
        changepoints = collapse_det.detect_changepoints(collapse_series, delta=cp_delta)
        all_invariant_histories.append(ppm.get_history())

        mean_c = float(np.mean(collapse_series))
        label = f"M={monitoring} V={verifier} E={entropy} S={seed}"
        if (idx + 1) % 8 == 0 or idx == len(grid) - 1:
            elapsed = time.time() - t0
            print(f"  [{idx+1:>3}/{len(grid)}] {label:<35} "
                  f"collapse={mean_c:.3f}  cp={changepoints}  t={elapsed:.1f}s")

    # ── Global analysis ──────────────────────────────────────────────
    print("\n  Running global analysis...")

    rdis = compute_rdis(all_records)
    t_stab = compute_transition_stability(all_records)
    inv_score = compute_invariance_score(all_invariant_histories)
    abl_sens = compute_ablation_sensitivity(all_records)
    classification = classify_structure(inv_score, rdis["dominant_score"], t_stab)

    # Phase diagram: mean collapse per factor combination
    phase: dict = {}
    for rec in all_records:
        key = f"M={rec['monitoring']}_V={rec['verifier']}_E={rec['entropy']}"
        phase.setdefault(key, []).append(rec["collapse_score"])
    phase_diagram = {k: float(np.mean(v)) for k, v in phase.items()}

    summary = {
        "experiment": "PPM-EA",
        "total_conditions": len(grid),
        "total_records": len(all_records),
        "invariance_score": inv_score,
        "rdis": rdis,
        "transition_stability": t_stab,
        "ablation_sensitivity": abl_sens,
        "classification": classification,
        "phase_diagram": phase_diagram,
        "global_collapse_mean": float(np.mean([r["collapse_score"] for r in all_records])),
        "global_drift_mean": float(np.mean([r["drift"] for r in all_records])),
        "elapsed_seconds": round(time.time() - t0, 3),
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w") as f:
        json.dump({"summary": summary, "records": all_records}, f, indent=2)

    print("\n" + "=" * 64)
    print(f"  DONE -- {len(all_records)} records saved to {LOG_PATH}")
    print(f"  Classification      : {classification}")
    print(f"  RDIS dominant       : {rdis['dominant_interaction']}  ({rdis['dominant_score']:.4f})")
    print(f"  Invariance score    : {inv_score:.4f}")
    print(f"  Transition stability: {t_stab:.4f}")
    print(f"  Ablation sensitivity: {abl_sens:.4f}")
    print("=" * 64)
    print("\n  Run:  python post_run_report.py\n")


if __name__ == "__main__":
    run_experiment()
