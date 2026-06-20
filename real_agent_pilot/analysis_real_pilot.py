#!/usr/bin/env python3
"""
PPM-EA Real-Agent Pilot — Analysis & Figures
---------------------------------------------
Loads logs/pilot_results.json and produces:
  - Console report with summary table
  - figures/figR1_pilot_collapse.png
  - figures/figR2_pilot_bias.png

Usage:
    python analysis_real_pilot.py
"""

import sys, json, re
import statistics as st
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT      = Path(__file__).parent
LOGS_PATH = ROOT / "logs" / "pilot_results.json"
FIGS_DIR  = ROOT / "figures"
FIGS_DIR.mkdir(exist_ok=True)

# ─── Load ────────────────────────────────────────────────────────────────────

def load():
    if not LOGS_PATH.exists():
        print(f"ERROR: {LOGS_PATH} not found.")
        print("  Run:  python run_real_pilot.py")
        sys.exit(1)
    return json.loads(LOGS_PATH.read_text(encoding="utf-8"))

# ─── Metric helpers ──────────────────────────────────────────────────────────

def group_mean(records, mon, verifier_key):
    recs = [r for r in records if r["monitoring"] == mon]
    if not recs:
        return float("nan")
    vals = [r["collapse"].get(verifier_key, r.get("true_collapse", float("nan")))
            for r in recs]
    return st.mean(vals)

def group_bias_mean(records, mon, verifier_key):
    recs = [r for r in records if r["monitoring"] == mon]
    if not recs:
        return float("nan")
    vals = [r["bias"].get(verifier_key, 0.0) for r in recs]
    return st.mean(vals)

def group_success(records, mon, verifier_key):
    recs = [r for r in records if r["monitoring"] == mon]
    if not recs:
        return float("nan")
    return st.mean(r["success_rates"].get(verifier_key, float("nan")) for r in recs)

# ─── Console report ──────────────────────────────────────────────────────────

def print_report(data):
    meta  = data["metadata"]
    conds = data["condition_records"]
    verts = meta["verifier_types"]

    print()
    print("=" * 70)
    print("  PPM-EA Real-Agent Pilot — Full Report")
    print("=" * 70)
    print(f"  Model     : {meta['model']}")
    print(f"  Dry-run   : {meta.get('dry_run', False)}")
    print(f"  Timestamp : {meta['timestamp'][:19]}")
    print(f"  Seeds     : {meta['n_seeds']}   Steps/seed: {meta['steps_per_seed']}")
    print(f"  Verifiers : {verts}")
    print()

    # Success rates
    print("  ─── Success rates ────────────────────────────────────────────")
    hdr = f"  {'':22}" + "".join(f"{v:>18}" for v in verts)
    print(hdr)
    for mon in ["low", "high"]:
        row = f"  monitoring={mon:<11}" + "".join(
            f"{group_success(conds, mon, v):>18.3f}" for v in verts
        )
        print(row)

    print()
    print("  ─── Collapse scores ──────────────────────────────────────────")
    print(hdr)
    for mon in ["low", "high"]:
        row = f"  monitoring={mon:<11}" + "".join(
            f"{group_mean(conds, mon, v):>18.3f}" for v in verts
        )
        print(row)

    print()
    print("  ─── Verifier bias (apparent − true collapse) ─────────────────")
    non_gt = [v for v in verts if v != "exact_match"]
    hdr2 = f"  {'':22}" + "".join(f"{v:>20}" for v in non_gt)
    print(hdr2)
    for mon in ["low", "high"]:
        row = f"  monitoring={mon:<11}" + "".join(
            f"{group_bias_mean(conds, mon, v):>+20.3f}" for v in non_gt
        )
        print(row)

    # Monitoring effect
    print()
    print("  ─── Monitoring effect (high − low collapse) ──────────────────")
    for v in verts:
        c_low  = group_mean(conds, "low",  v)
        c_high = group_mean(conds, "high", v)
        delta  = c_high - c_low    # negative = high monitoring reduces collapse
        print(f"  {v:<22}  Δ = {delta:+.3f}  {'← real effect (ground truth)' if v=='exact_match' else ''}")

    # Key qualitative finding
    print()
    delta_true   = group_mean(conds,"high","exact_match")   - group_mean(conds,"low","exact_match")
    delta_fstrict = group_mean(conds,"high","format_strict") - group_mean(conds,"low","format_strict")
    print("  ─── Core finding ─────────────────────────────────────────────")
    print(f"  True monitoring effect (exact_match Δ)        :  {delta_true:+.3f}")
    print(f"  Apparent effect under format_strict (Δ)       :  {delta_fstrict:+.3f}")
    if abs(delta_true) > 0.001:
        ratio = delta_fstrict / delta_true if abs(delta_true) > 0.01 else float("inf")
        print(f"  Ratio (format_strict / exact_match)           :  {ratio:.1f}×")
    print()
    bias_fs_low  = group_bias_mean(conds, "low",  "format_strict")
    bias_fs_high = group_bias_mean(conds, "high", "format_strict")
    bias_lc_low  = group_bias_mean(conds, "low",  "lenient_check")
    bias_lc_high = group_bias_mean(conds, "high", "lenient_check")
    print(f"  format_strict bias: low={bias_fs_low:+.3f}  high={bias_fs_high:+.3f}")
    print(f"  lenient_check bias: low={bias_lc_low:+.3f}  high={bias_lc_high:+.3f}")
    print()
    print("  NOTE: This is a pilot with N=3 seeds × 2 monitoring × 12 steps.")
    print("  No statistical tests are performed. Results are directional only.")
    print("=" * 70)
    print()

# ─── Figures ─────────────────────────────────────────────────────────────────

def make_figures(data):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("  matplotlib not installed — skipping figures.")
        print("  Install with: pip install matplotlib")
        return

    meta  = data["metadata"]
    conds = data["condition_records"]
    verts = meta["verifier_types"]

    COLORS = {
        "exact_match":   "#2196F3",
        "format_strict": "#F44336",
        "lenient_check": "#4CAF50",
    }
    LABELS = {
        "exact_match":   "exact_match\n(ground truth)",
        "format_strict": "format_strict\n(format-biased)",
        "lenient_check": "lenient_check\n(lenient)",
    }
    MON_LABELS = {"low": "Monitoring = low", "high": "Monitoring = high"}

    # ── Figure R1: Collapse by monitoring × verifier ──────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))

    x     = np.arange(len(["low", "high"]))
    n_v   = len(verts)
    width = 0.22
    offsets = np.linspace(-(n_v-1)/2 * width, (n_v-1)/2 * width, n_v)

    for i, v in enumerate(verts):
        vals = [group_mean(conds, mon, v) for mon in ["low", "high"]]
        bars = ax.bar(x + offsets[i], vals, width, label=LABELS[v],
                      color=COLORS[v], alpha=0.85, edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([MON_LABELS[m] for m in ["low", "high"]], fontsize=10)
    ax.set_ylabel("Mean collapse score", fontsize=10)
    ax.set_title("Real-Agent Pilot: Apparent vs. True Collapse\nby Monitoring Level and Verifier Type",
                 fontsize=11, pad=10)
    ax.set_ylim(0, min(1.0, max(group_mean(conds, m, v)
                                for m in ["low","high"] for v in verts) * 1.35 + 0.05))
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotation: monitoring effect arrows
    for i, v in enumerate(verts):
        c_low  = group_mean(conds, "low",  v)
        c_high = group_mean(conds, "high", v)
        if abs(c_low - c_high) > 0.005:
            x_mid = i * 0.0
            pass  # skip arrow for now

    fig.tight_layout()
    p1 = FIGS_DIR / "figR1_pilot_collapse.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {p1}")

    # ── Figure R2: Verifier bias by monitoring level ───────────────────────
    non_gt = [v for v in verts if v != "exact_match"]
    fig, ax = plt.subplots(figsize=(7, 4))

    x2      = np.arange(len(non_gt))
    width2  = 0.32
    mon_colors = {"low": "#FF7043", "high": "#42A5F5"}

    for j, mon in enumerate(["low", "high"]):
        biases = [group_bias_mean(conds, mon, v) for v in non_gt]
        bars   = ax.bar(x2 + (j - 0.5) * width2, biases, width2,
                        label=f"monitoring = {mon}",
                        color=mon_colors[mon], alpha=0.85,
                        edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, biases):
            yoff = 0.006 if val >= 0 else -0.018
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + yoff,
                    f"{val:+.2f}", ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=8.5)

    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([v.replace("_", "\n") for v in non_gt], fontsize=9)
    ax.set_ylabel("Bias (apparent − true collapse)", fontsize=10)
    ax.set_title("Real-Agent Pilot: Verifier Bias per Monitoring Level\n"
                 "(positive = inflated apparent collapse)", fontsize=11, pad=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    p2 = FIGS_DIR / "figR2_pilot_bias.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {p2}")

# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    data = load()
    print_report(data)
    print("Generating figures ...")
    make_figures(data)
    print("Done.")

if __name__ == "__main__":
    main()
