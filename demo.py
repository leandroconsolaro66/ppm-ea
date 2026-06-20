#!/usr/bin/env python3
"""
PPM-EA Quick Demo
-----------------
Demonstrates the central finding in under 5 seconds:

  The same agent behavior produces radically different collapse
  readings depending on which verifier observes it.

  Under a random verifier:  collapse ~ 0.46  (looks like failure)
  Under ensemble_3:         collapse ~ 0.13  (near true value)
  Ground truth (CCS):       collapse ~ 0.09  (real agent performance)

Usage:
    python demo.py
"""

import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

import yaml
from pathlib import Path

from executor.extended_sandbox_runner import ExtendedSandboxRunner
from core.collapse import CollapseDetector

CONFIG_PATH = Path(__file__).parent / "config" / "verifier_study.yaml"


def demo():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # One agent condition: high monitoring, low entropy (best-case agent)
    monitoring = "high"
    entropy    = "low"
    seeds      = [42, 43, 44, 45, 46]
    n_tasks    = 4
    col        = CollapseDetector()

    verifier_types = config["verifier_types"]

    print()
    print("=" * 62)
    print("  PPM-EA DEMO — Verifier Artifact Detection")
    print("=" * 62)
    print(f"  Agent condition: monitoring={monitoring}, entropy={entropy}")
    print(f"  Seeds: {seeds}  |  Tasks per condition: {n_tasks}")
    print()
    print("  Question: Does verifier choice change what we measure")
    print("  about an agent whose true performance is fixed?")
    print()

    # Accumulate results per verifier type
    results: dict = {vt: {"apparent": [], "true": [], "bias": []} for vt in verifier_types}

    for seed in seeds:
        runner = ExtendedSandboxRunner(config, seed=seed)
        for vt in verifier_types:
            for task_id in range(n_tasks):
                r = runner.run_task(monitoring, entropy, vt, task_id)
                results[vt]["apparent"].append(r["apparent_collapse"])
                results[vt]["true"].append(r["true_collapse"])
                results[vt]["bias"].append(r["verifier_bias"])

    # Header
    W = 62
    print(f"  {'Verifier':<22}  {'apparent':>9}  {'true(CCS)':>9}  {'bias':>7}  note")
    print("  " + "-" * (W - 2))

    order = ["ensemble_3", "high_reliability", "human_sim",
             "low_reliability", "random_baseline"]

    notes = {
        "ensemble_3":       "majority vote of 3 — best observer",
        "high_reliability": "accurate automated checker",
        "human_sim":        "leniency + anchoring bias",
        "low_reliability":  "mediocre checker",
        "random_baseline":  "ignores agent — pure noise",
    }

    true_mean_global = float(np.mean(results["ensemble_3"]["true"]))

    for vt in order:
        app  = float(np.mean(results[vt]["apparent"]))
        true = float(np.mean(results[vt]["true"]))
        bias = float(np.mean(results[vt]["bias"]))
        note = notes[vt]
        marker = " <-- baseline" if vt == "random_baseline" else ""
        print(f"  {vt:<22}  {app:9.3f}  {true:9.3f}  {bias:+7.3f}  {note}{marker}")

    print()
    print("  Ground truth (mean across all seeds/tasks):")
    print(f"    True collapse (CCS) = {true_mean_global:.3f}")
    print()

    # Key finding
    random_apparent = float(np.mean(results["random_baseline"]["apparent"]))
    ensemble_apparent = float(np.mean(results["ensemble_3"]["apparent"]))
    inflation = random_apparent - true_mean_global

    print("  Key finding:")
    print(f"    random_baseline reports collapse = {random_apparent:.3f}")
    print(f"    ensemble_3      reports collapse = {ensemble_apparent:.3f}")
    print(f"    true CCS                        = {true_mean_global:.3f}")
    print(f"    => random verifier inflates collapse by +{inflation:.3f} "
          f"({inflation / true_mean_global * 100:.0f}% over truth)")
    print()
    print("  Conclusion:")
    print("    A poorly chosen verifier can make a high-performing agent")
    print("    appear to be in a COLLAPSING regime.")
    print("    The agent's behavior did not change. Only the observer did.")
    print()
    print("  Full experiments:")
    print("    python run_experiment.py      # Experiment 1 (3-factor grid)")
    print("    python run_verifier_study.py  # Experiment 2 (verifier study)")
    print("=" * 62)
    print()


if __name__ == "__main__":
    demo()
