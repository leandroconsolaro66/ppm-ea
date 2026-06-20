#!/usr/bin/env python3
"""
PPM-EA Figure Generator
Produces all figures used in the NeurIPS workshop paper from existing logs.

Usage:
    cd ppm_ea
    pip install matplotlib   # one-time, not in requirements.txt
    python figures/generate_figures.py

Output: figures/fig{1-5}.png  (300 dpi, paper-ready)
"""

import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap
except ImportError:
    print("matplotlib not installed. Run: pip install matplotlib")
    sys.exit(1)

ROOT    = Path(__file__).parent.parent
LOG1    = ROOT / "logs" / "results.json"
LOG2    = ROOT / "logs" / "verifier_study_results.json"
FIG_DIR = ROOT / "figures"

GREY   = "#4a4a4a"
BLUE   = "#2471a3"
GREEN  = "#1a7a40"
RED    = "#c0392b"
ORANGE = "#e67e22"
PURPLE = "#7d3c98"

# NeurIPS-style: clean, serif labels, tight layout
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.titlesize":   10,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "figure.dpi":       150,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linewidth":   0.5,
})


def load():
    with open(LOG1) as f: e1 = json.load(f)
    with open(LOG2) as f: e2 = json.load(f)
    return e1, e2


# ── Figure 1: Phase diagram — Experiment 1 ───────────────────────────────────
def fig1_phase_diagram(e1):
    phase = e1["summary"]["phase_diagram"]
    # 8 regimes ordered by mean collapse
    order = [
        ("M=high\nV=high\nE=low",  "M=high_V=high_E=low"),
        ("M=high\nV=high\nE=high", "M=high_V=high_E=high"),
        ("M=low\nV=high\nE=low",   "M=low_V=high_E=low"),
        ("M=low\nV=high\nE=high",  "M=low_V=high_E=high"),
        ("M=high\nV=low\nE=low",   "M=high_V=low_E=low"),
        ("M=high\nV=low\nE=high",  "M=high_V=low_E=high"),
        ("M=low\nV=low\nE=low",    "M=low_V=low_E=low"),
        ("M=low\nV=low\nE=high",   "M=low_V=low_E=high"),
    ]
    labels  = [o[0] for o in order]
    values  = [phase[o[1]] for o in order]
    colors  = [GREEN if v < 0.25 else ORANGE if v < 0.50 else RED for v in values]

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    bars = ax.bar(range(len(values)), values, color=colors, width=0.65, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Mean Collapse Score  C̄")
    ax.set_ylim(0, 0.60)
    ax.set_title("Figure 1 — Phase Diagram: Mean Collapse Score per Regime (Experiment 1, N=160)", pad=8)
    ax.axhline(0.25, color=GREEN,  ls="--", lw=0.8, alpha=0.7, label="stable threshold (0.25)")
    ax.axhline(0.50, color=ORANGE, ls="--", lw=0.8, alpha=0.7, label="collapsing threshold (0.50)")

    # value labels
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7)

    patches = [
        mpatches.Patch(color=GREEN,  label="Stable  (C < 0.25)"),
        mpatches.Patch(color=ORANGE, label="Marginal (0.25–0.50)"),
        mpatches.Patch(color=RED,    label="Collapsing (C ≥ 0.50)"),
    ]
    ax.legend(handles=patches, fontsize=7.5, loc="upper left", framealpha=0.9)
    ax.set_xlabel("Regime (M = monitoring, V = verifier, E = entropy)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_phase_diagram.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved fig1_phase_diagram.png")


# ── Figure 2: RDIS interaction chart — Experiment 1 ──────────────────────────
def fig2_rdis(e1):
    scores = e1["summary"]["rdis"]["all_scores"]
    order = [
        ("M×V×E", "monitoringxverifierxentropy"),
        ("M×V",   "monitoringxverifier"),
        ("V×E",   "verifierxentropy"),
        ("V",     "verifier"),
        ("M×E",   "monitoringxentropy"),
        ("M",     "monitoring"),
        ("E",     "entropy"),
    ]
    labels = [o[0] for o in order]
    values = [scores[o[1]] for o in order]
    colors = [PURPLE if "×" in l and l.count("×") > 1 else BLUE if "×" in l else RED if l == "V" else GREY
              for l in labels]

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    bars = ax.barh(range(len(values)), values, color=colors, height=0.55, edgecolor="white")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("η² (eta-squared, between-group variance fraction)")
    ax.set_xlim(0, 0.55)
    ax.set_title("Figure 2 — RDIS: Factor Interaction Effects on Collapse Variance (Exp. 1)", pad=8)
    ax.axvline(0.30, color="black", ls=":", lw=0.8, alpha=0.5, label="η²=0.30 reference")
    for bar, v in zip(bars, values):
        ax.text(v + 0.005, bar.get_y() + bar.get_height()/2, f"{v:.4f}",
                va="center", fontsize=7.5)
    patches = [
        mpatches.Patch(color=RED,    label="Main: Verifier (dominant single factor)"),
        mpatches.Patch(color=BLUE,   label="Two-way interaction"),
        mpatches.Patch(color=PURPLE, label="Three-way interaction (global max)"),
        mpatches.Patch(color=GREY,   label="Main: Monitoring / Entropy"),
    ]
    ax.legend(handles=patches, fontsize=7, loc="lower right", framealpha=0.9)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_rdis_interactions.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved fig2_rdis_interactions.png")


# ── Figure 3: Verifier attribution — Experiment 2 ────────────────────────────
def fig3_attribution(e2):
    attr = e2["summary"]["verifier_attribution"]
    order = ["ensemble_3", "high_reliability", "human_sim", "low_reliability", "random_baseline"]
    labels_clean = ["ensemble_3", "high_reliability", "human_sim", "low_reliability", "random_baseline"]
    means = [attr[v]["mean_bias"] for v in order]
    abss  = [attr[v]["abs_mean"]  for v in order]
    stds  = [attr[v]["std_bias"]  for v in order]
    colors_mean = [GREEN if m < 0.02 else ORANGE if m < 0.15 else RED for m in means]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.2))

    # Left: mean bias
    bars1 = ax1.barh(range(len(means)), means, color=colors_mean, height=0.5,
                     edgecolor="white", xerr=stds, error_kw={"ecolor":"#aaa","capsize":3,"lw":0.8})
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels(labels_clean, fontsize=8.5)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_xlabel("Mean Bias  (apparent − true collapse)")
    ax1.set_title("(a) Mean Systematic Bias per Verifier", fontsize=9)
    ax1.set_xlim(-0.05, 0.45)
    for bar, v in zip(bars1, means):
        ax1.text(max(v,0) + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{v:+.3f}", va="center", fontsize=7.5)
    ax1.invert_yaxis()

    # Right: absolute error
    bars2 = ax2.barh(range(len(abss)), abss, color=[BLUE]*5, height=0.5, edgecolor="white")
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels(labels_clean, fontsize=8.5)
    ax2.set_xlabel("Mean |Bias|  (absolute reporting error)")
    ax2.set_title("(b) Absolute Error per Verifier", fontsize=9)
    ax2.set_xlim(0, 0.38)
    for bar, v in zip(bars2, abss):
        ax2.text(v + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{v:.3f}", va="center", fontsize=7.5)
    ax2.invert_yaxis()

    fig.suptitle("Figure 3 — Verifier Attribution: Systematic Bias (Experiment 2, N=400)", y=1.02, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_verifier_attribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved fig3_verifier_attribution.png")


# ── Figure 4: RDIS inversion — apparent vs. true ─────────────────────────────
def fig4_rdis_inversion(e2):
    rd  = e2["summary"]["rdis_decomposed"]
    app = rd["apparent"]
    tru = rd["true"]
    factors = [
        ("verifier_type",   "Verifier Type"),
        ("V×E",             "V×E (verifier_type×entropy)"),
        ("monitoring",      "Monitoring"),
        ("M×E",             "M×E (monitoring×entropy)"),
        ("entropy",         "Entropy"),
    ]
    # Fix: use actual keys
    key_map = {
        "verifier_type": "verifier_type",
        "V×E":           "entropyxverifier_type",
        "monitoring":    "monitoring",
        "M×E":           "monitoringxentropy",
        "entropy":       "entropy",
    }

    x       = np.arange(len(factors))
    w       = 0.35
    app_v   = [app.get(key_map[f[0]], 0) for f in factors]
    tru_v   = [tru.get(key_map[f[0]], 0) for f in factors]
    labels  = [f[1] for f in factors]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    b1 = ax.bar(x - w/2, app_v, w, label="η² on apparent collapse", color=BLUE,   alpha=0.85, edgecolor="white")
    b2 = ax.bar(x + w/2, tru_v, w, label="η² on true collapse (CCS)", color=GREEN, alpha=0.85, edgecolor="white")

    for bar, v in zip(b1, app_v):
        if v > 0.02:
            ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f"{v:.3f}", ha="center", fontsize=7.5, color=BLUE)
    for bar, v in zip(b2, tru_v):
        if v > 0.02:
            ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f"{v:.3f}", ha="center", fontsize=7.5, color=GREEN)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("η² (eta-squared)")
    ax.set_ylim(0, 0.32)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title(
        "Figure 4 — RDIS Inversion: Factor Effects on Apparent vs. True Collapse (Experiment 2)\n"
        "Monitoring η² rises from 0.055 → 0.238 when verifier noise is removed; "
        "Verifier Type drops from 0.254 → 0.005",
        fontsize=8.5, pad=8
    )

    # Annotation arrows
    ax.annotate("Artifact\n(drops to ~0)", xy=(0+w/2, tru_v[0]+0.003), xytext=(0+w/2+0.3, 0.18),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
                fontsize=7.5, color=RED, ha="center")
    ax.annotate("Real signal\n(revealed)", xy=(2+w/2, tru_v[2]+0.003), xytext=(2+w/2+0.35, 0.27),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0),
                fontsize=7.5, color=GREEN, ha="center")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_rdis_inversion.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved fig4_rdis_inversion.png")


# ── Figure 5: Phase divergence — apparent vs. true ───────────────────────────
def fig5_phase_divergence(e2):
    pd2 = e2["summary"]["phase_diagrams"]
    conds = sorted(pd2["apparent"].keys())
    labels = [c.replace("M=", "M=").replace("_E=", "\nE=") for c in conds]
    app_v  = [pd2["apparent"][c] for c in conds]
    tru_v  = [pd2["true"][c]     for c in conds]
    div_v  = [pd2["divergence"][c] for c in conds]

    x = np.arange(len(conds))
    w = 0.3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))

    ax1.bar(x - w/2, app_v, w, label="Apparent (observed)", color=BLUE,  alpha=0.85, edgecolor="white")
    ax1.bar(x + w/2, tru_v, w, label="True CCS (ground truth)", color=GREEN, alpha=0.85, edgecolor="white")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Mean Collapse Score"); ax1.set_ylim(0, 0.55)
    ax1.legend(fontsize=8); ax1.set_title("(a) Apparent vs. True Collapse", fontsize=9)
    for i,(a,t) in enumerate(zip(app_v, tru_v)):
        ax1.text(i-w/2, a+0.008, f"{a:.3f}", ha="center", fontsize=7, color=BLUE)
        ax1.text(i+w/2, t+0.008, f"{t:.3f}", ha="center", fontsize=7, color=GREEN)

    bars = ax2.bar(x, div_v, 0.5, color=[RED if d > 0.10 else ORANGE for d in div_v],
                   edgecolor="white", alpha=0.85)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Divergence  (apparent − true)"); ax2.set_ylim(0, 0.20)
    ax2.axhline(0.05, color="black", ls=":", lw=0.8, alpha=0.6, label="5% threshold")
    ax2.legend(fontsize=8); ax2.set_title("(b) Verifier-Induced Divergence", fontsize=9)
    for bar, v in zip(bars, div_v):
        ax2.text(bar.get_x()+bar.get_width()/2, v+0.003, f"+{v:.3f}",
                 ha="center", fontsize=7.5)

    fig.suptitle("Figure 5 — Phase Diagram Divergence: Apparent vs. True Collapse by (M, E) Condition",
                 y=1.01, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_phase_divergence.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved fig5_phase_divergence.png")


if __name__ == "__main__":
    print(f"Loading logs from {ROOT/'logs'}")
    e1, e2 = load()
    print("Generating figures...")
    fig1_phase_diagram(e1)
    fig2_rdis(e1)
    fig3_attribution(e2)
    fig4_rdis_inversion(e2)
    fig5_phase_divergence(e2)
    print(f"\nDone. Figures saved to {FIG_DIR}/")
