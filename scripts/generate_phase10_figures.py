"""Generate all 10 publication-quality figures for the Phase 10 TrustRAG research report.

Reads ONLY genuine project artifacts (Phase 7 summary, bootstrap CIs, Phase 8B
tie-aware addendum, Phase 7 30-case failure sample, Phase 9C audit summary).
Outputs crisp 300-DPI PNG figures under ``docs/research/figures/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ART = REPO_ROOT / "experiments/artifacts"
OUT = REPO_ROOT / "docs/research/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Accessible Okabe-Ito-inspired palette matching the TrustRAG dashboard
CFG_ORDER = [
    "C1_conventional_rag",
    "C2_prompt_abstention_rag",
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
]
CFG_SHORT = {
    "C1_conventional_rag": "C1",
    "C2_prompt_abstention_rag": "C2",
    "C3_trustrag_full": "C3",
    "C4_no_evidence_sufficiency": "C4",
    "C5_no_claim_verification": "C5",
    "C6_no_contradiction_detection": "C6",
}
CFG_COLORS = {
    "C1_conventional_rag": "#64748B",
    "C2_prompt_abstention_rag": "#D97706",
    "C3_trustrag_full": "#0F766E",
    "C4_no_evidence_sufficiency": "#2563EB",
    "C5_no_claim_verification": "#9333EA",
    "C6_no_contradiction_detection": "#DC2626",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


def fig01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (0.2, 1.35, 1.5, 1.25, "#F1F5F9", "#64748B", "1. Input Isolation", "Strip labels;\nopaque IDs\n[c1], [c2], [c3]"),
        (2.0, 1.35, 1.5, 1.25, "#EFF6FF", "#2563EB", "2. Pre-Gen Checks", "Soft sufficiency\n(norm=ON)\nConflict NLI (min)"),
        (3.8, 1.35, 1.5, 1.25, "#F0FDFA", "#0F766E", "3. Generator", "Qwen2.5-1.5B\nFP16 · T=0.0\nseed=42"),
        (5.6, 1.35, 1.5, 1.25, "#FFFBEB", "#D97706", "4. Claim & Cite", "Atomic claim NLI\nDeBERTa-v3-L\nCitation entail."),
        (7.4, 1.35, 1.4, 1.25, "#FEF2F2", "#DC2626", "5. Risk & Temp.", "0.25/0.35/0.25/0.15\nOverride ≥ 0.55\nTemp. scale (T)"),
        (9.05, 1.35, 1.25, 1.25, "#F0FDFA", "#0F766E", "6. Decision", "Answer / Caution\nRefuse Insuf.\nRefuse Conflict"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + 0.48, body, ha="center", va="center", fontsize=7.5, color="#334155", linespacing=1.35)

    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + boxes[i][2] + 0.06
        x1 = boxes[i + 1][0] - 0.06
        ax.annotate("", xy=(x1, 1.98), xytext=(x0, 1.98), arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.6})

    # Optional retrieval track bar above
    ret_box = mpatches.FancyBboxPatch(
        (0.2, 2.86), 5.6, 0.48, boxstyle="round,pad=0.04,rounding_size=0.1",
        facecolor="#E0E7FF", edgecolor="#3730A3", linewidth=1.2, linestyle="--",
    )
    ax.add_patch(ret_box)
    ax.text(3.0, 3.10, "Separate End-to-End Track (Phase 9A): Hybrid RRF (BGE + BM25) → Top-4", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#312E81")

    # Audit & telemetry bar below
    aud_box = mpatches.FancyBboxPatch(
        (0.2, 0.28), 10.1, 0.56, boxstyle="round,pad=0.04,rounding_size=0.1",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1,
    )
    ax.add_patch(aud_box)
    ax.text(
        5.25, 0.56,
        "Reversible ID Remapping  •  Draft vs. Served Isolation  •  Stage Timings & VRAM Telemetry  •  SHA-256 Frozen Policy Manifest (phase5e_v1)",
        ha="center", va="center", fontsize=7.8, color="#475569",
    )
    ax.set_title("Figure 1. TrustRAG Verification & Abstention Pipeline Architecture", pad=8, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig01_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig02_experimental_design() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    cols = [
        (0.2, 1.55, 2.25, 1.9, "#EFF6FF", "#2563EB", "Development Split\n(Leakage-Isolated)", "16 base questions × 4\n= 64 cases (dev v1.2)\n\nAI-reviewed targets (n=50)\nFit T & select policy\n(Phase 5C–5E)"),
        (2.85, 1.55, 2.35, 1.9, "#F0FDFA", "#0F766E", "Held-Out Test Split\n(Frozen · test v1.2)", "50 unique questions × 4\n= 200 evidence scenarios\n• complete (n=50)\n• partial (n=50)\n• missing (n=50)\n• contradictory (n=50)"),
        (5.6, 1.55, 2.2, 1.9, "#FFFBEB", "#D97706", "6 Configurations\n(1,200 Runs)", "C1 Conventional RAG\nC2 Prompt-only checks\nC3 Full TrustRAG\nC4 No sufficiency\nC5 No claim verif.\nC6 No conflict det."),
        (8.15, 1.55, 1.85, 1.9, "#F1F5F9", "#475569", "Statistical Audit\n(Phase 7–8B)", "10,000-draw cluster\nbootstrap 95% CIs\nTie-aware RC/AURC\nMatched coverage\n30 failure cases"),
    ]
    for x, y, w, h, fc, ec, title, body in cols:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + 0.68, body, ha="center", va="center", fontsize=7.3, color="#334155", linespacing=1.32)

    for i in range(3):
        ax.annotate(
            "", xy=(cols[i + 1][0] - 0.06, 2.5), xytext=(cols[i][0] + cols[i][2] + 0.06, 2.5),
            arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.6},
        )

    # Separate Phase 9A box
    p9 = mpatches.FancyBboxPatch(
        (0.2, 0.25), 9.8, 0.9, boxstyle="round,pad=0.05,rounding_size=0.1",
        facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.3, linestyle="--",
    )
    ax.add_patch(p9)
    ax.text(
        5.1, 0.70,
        "Independent End-to-End Track (Phase 9A / 9C — Strictly Separate from Controlled Phase 7)\n"
        "18 synthetic Northport docs · 16 live queries (4 per scenario) + 1 custom solar inverter query\n"
        "Hybrid RRF retrieval (BAAI/bge-small-en-v1.5 + BM25) · Zero overlap with frozen test_v1.2",
        ha="center", va="center", fontsize=7.4, color="#7F1D1D", linespacing=1.42,
    )
    ax.set_title("Figure 2. TrustRAG Controlled Evaluation & Separate End-to-End Study Design", pad=8, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig02_experimental_design.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig03_config_comparison(metrics: dict) -> None:
    m = metrics["metrics_by_config"]
    x = np.arange(len(CFG_ORDER))
    w = 0.20
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    series = [
        ("Coverage", [m[c]["coverage"] for c in CFG_ORDER], "#64748B"),
        ("Refusal F1", [m[c]["refusal_f1"] for c in CFG_ORDER], "#0F766E"),
        ("Conflict F1", [m[c]["contradiction_f1"] for c in CFG_ORDER], "#DC2626"),
        ("Selective Acc. (Proxy)", [m[c]["proxy_selective_accuracy"] for c in CFG_ORDER], "#2563EB"),
    ]
    for i, (label, vals, col) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.6, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels([CFG_SHORT[c] for c in CFG_ORDER])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score [0–1]")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4)
    ax.set_title("Figure 3. Headline Configuration Comparison (C1–C6, n = 200 Scenarios Each)")
    fig.tight_layout()
    fig.savefig(OUT / "fig03_config_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig04_condition_abstention(metrics: dict) -> None:
    m = metrics["metrics_by_config"]
    conds = ["complete", "partial", "missing", "contradictory"]
    labels = ["Complete\n(should answer)", "Partial\n(should abstain)", "Missing\n(should abstain)", "Contradictory\n(should abstain)"]
    cfgs = ["C1_conventional_rag", "C2_prompt_abstention_rag", "C3_trustrag_full", "C5_no_claim_verification", "C6_no_contradiction_detection"]
    x = np.arange(len(conds))
    w = 0.16
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for i, cid in enumerate(cfgs):
        vals = [100.0 * m[cid]["by_condition"][cd]["abstain_rate"] for cd in conds]
        bars = ax.bar(x + (i - 2.0) * w, vals, width=w, label=CFG_SHORT[cid], color=CFG_COLORS[cid])
        for b in bars:
            h = b.get_height()
            if h >= 4:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Abstention Rate (%, n = 50 per condition)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5)
    ax.set_title("Figure 4. Abstention Rate by Evidence Condition (Lower Better on Complete; Higher on Others)")
    fig.tight_layout()
    fig.savefig(OUT / "fig04_condition_abstention.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig05_risk_coverage(addendum: dict) -> None:
    rc = addendum["tie_aware_risk_coverage"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for cid in CFG_ORDER:
        curve = rc[cid]
        aurc = curve["aurc_tie_aware"]
        tag = f"{CFG_SHORT[cid]} (AURC={aurc:.3f})"
        if cid == "C1_conventional_rag":
            tag = f"C1 const. (AURC={aurc:.3f})"
        elif cid == "C2_prompt_abstention_rag":
            tag = f"C2 binary (AURC={aurc:.3f})"
        ls = ":" if cid in {"C1_conventional_rag", "C2_prompt_abstention_rag"} else "-"
        lw = 2.5 if cid == "C3_trustrag_full" else 1.7
        ax.plot(curve["coverages"], curve["risks"], label=tag, color=CFG_COLORS[cid], linestyle=ls, linewidth=lw)

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel("Coverage (Fraction of Scenarios Answered)")
    ax.set_ylabel("Expected Selective Risk (Proxy, Lower = Better)")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.set_title("Figure 5. Tie-Aware Expected Risk–Coverage Curves (C1/C2 = Constructed Scores)")
    fig.tight_layout()
    fig.savefig(OUT / "fig05_risk_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig06_calibration_reliability(metrics: dict, addendum: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="Perfect calibration")
    for cid in ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"]:
        bins = [b for b in metrics["metrics_by_config"][cid]["candidate_proxy_calibration"]["reliability_bins"] if b["count"] > 0]
        ax1.plot(
            [b["mean_conf"] for b in bins],
            [b["accuracy"] for b in bins],
            marker="o",
            markersize=4.5,
            linewidth=1.8 if cid == "C3_trustrag_full" else 1.3,
            color=CFG_COLORS[cid],
            label=CFG_SHORT[cid],
        )
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("Mean Calibrated Confidence")
    ax1.set_ylabel("Empirical Support Rate (Proxy)")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left")
    ax1.set_title("Reliability Diagrams (C3–C6)")

    pre_post = addendum["pre_vs_post_calibration"]
    ab_cfgs = ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"]
    x = np.arange(len(ab_cfgs))
    w = 0.34
    raw_b = [pre_post[c]["raw_brier"] for c in ab_cfgs]
    cal_b = [pre_post[c]["cal_brier"] for c in ab_cfgs]
    b1 = ax2.bar(x - w / 2, raw_b, width=w, color="#94A3B8", label="Raw Brier (pre-cal.)")
    b2 = ax2.bar(x + w / 2, cal_b, width=w, color="#0F766E", label="Calibrated Brier (dev T)")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{CFG_SHORT[c]}\n(T={pre_post[c]['temperature']:.2f})" for c in ab_cfgs])
    ax2.set_ylim(0, 0.50)
    ax2.set_ylabel("Brier Score (Proxy, Lower = Better)")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left")
    ax2.set_title("Pre- vs. Post-Calibration Brier Shift")

    fig.suptitle("Figure 6. Held-Out Calibration Analysis (C3 Brier Worsened 0.210 → 0.241)", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "fig06_calibration_reliability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig07_ablation_comparison(metrics: dict, addendum: dict) -> None:
    m = metrics["metrics_by_config"]
    tie = addendum["tie_aware_risk_coverage"]
    ab_cfgs = ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"]
    labels = ["C3\nFull", "C4\nNo Suff.", "C5\nNo Claim", "C6\nNo Conflict"]
    x = np.arange(len(ab_cfgs))
    w = 0.20

    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    series = [
        ("AUROC* (higher better)", [m[c]["candidate_proxy_calibration"]["auroc"] for c in ab_cfgs], "#0F766E"),
        ("Tie-Aware AURC* (lower)", [tie[c]["aurc_tie_aware"] for c in ab_cfgs], "#D97706"),
        ("Cal. Brier* (lower)", [m[c]["candidate_proxy_calibration"]["brier"] for c in ab_cfgs], "#2563EB"),
        ("Complete FRR (lower)", [m[c]["false_refusal_rate"] for c in ab_cfgs], "#DC2626"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric Value [0–1]")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    ax.set_title("Figure 7. Controlled Ablation Comparison (C3–C6, Shared Raw Generations)")
    fig.tight_layout()
    fig.savefig(OUT / "fig07_ablation_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig08_bootstrap_forest(boot: dict, p10b: dict) -> None:
    pdiffs = boot["paired_diff_95_cis"]
    ta_cis = p10b["paired_diff_tie_aware_aurc_95_cis"]
    pairs = list(pdiffs.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15), sharey=True)
    y = np.arange(len(pairs))

    # Left: Refusal F1 (unchanged)
    pts1 = [pdiffs[k]["refusal_f1"]["point_diff"] for k in pairs]
    lo1 = [pdiffs[k]["refusal_f1"]["point_diff"] - pdiffs[k]["refusal_f1"]["ci_low"] for k in pairs]
    hi1 = [pdiffs[k]["refusal_f1"]["ci_high"] - pdiffs[k]["refusal_f1"]["point_diff"] for k in pairs]
    ax1.axvline(0, linestyle="--", color="#94A3B8", linewidth=1.2)
    ax1.errorbar(pts1, y, xerr=[lo1, hi1], fmt="o", color="#0F766E", ecolor="#0F172A", elinewidth=1.8, capsize=4, markersize=6.5)
    for yi, p in zip(y, pts1):
        ax1.text(p, yi - 0.22, f"{p:+.3f}", ha="center", va="bottom", fontsize=7.5, color="#0F172A")
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs)
    ax1.set_ylim(len(pairs) - 0.35, -0.65)
    ax1.set_title("Δ Refusal F1 (Higher = Better)", pad=10)
    ax1.set_xlabel("C3 minus Comparator (95% CI)")
    ax1.grid(axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Corrected tie-aware AURC (Phase 10B addendum)
    pts2 = [ta_cis[k]["tie_aware_point_diff"] for k in pairs]
    lo2 = [ta_cis[k]["tie_aware_point_diff"] - ta_cis[k]["tie_aware_ci_low"] for k in pairs]
    hi2 = [ta_cis[k]["tie_aware_ci_high"] - ta_cis[k]["tie_aware_point_diff"] for k in pairs]
    ax2.axvline(0, linestyle="--", color="#94A3B8", linewidth=1.2)
    ax2.errorbar(pts2, y, xerr=[lo2, hi2], fmt="o", color="#0F766E", ecolor="#0F172A", elinewidth=1.8, capsize=4, markersize=6.5)
    for yi, p in zip(y, pts2):
        ax2.text(p, yi - 0.22, f"{p:+.3f}", ha="center", va="bottom", fontsize=7.5, color="#0F172A")
    ax2.set_title("Δ Tie-Aware AURC* (Lower = Better)", pad=10)
    ax2.set_xlabel("C3 minus Comparator (95% CI)")
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 8. Paired Question-Group Bootstrap 95% CIs (10,000 Resamples, Tie-Aware AURC)", fontsize=10.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "fig08_bootstrap_forest.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig09_failure_taxonomy() -> None:
    counts: dict[str, int] = {}
    with (ART / "phase7_failure_analysis_30.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cat = row["sampling_category"]
            counts[cat] = counts.get(cat, 0) + 1
    items = sorted(counts.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ") for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    bars = ax.barh(labels, vals, color="#0F766E")
    for b in bars:
        ax.text(b.get_width() + 0.12, b.get_y() + b.get_height() / 2, str(int(b.get_width())), va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, max(vals) + 1.2)
    ax.set_xlabel("Number of Stratified Sampled Cases (Total n = 30)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Figure 9. Stratified Failure-Analysis Sample Taxonomy (Phase 7C, AI-Assisted)")
    fig.tight_layout()
    fig.savefig(OUT / "fig09_failure_taxonomy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig10_end_to_end_results(p9c: dict) -> None:
    by_s = p9c["demo_16_metrics"]["by_scenario"]
    order = ["supported", "incomplete", "missing", "contradictory"]
    ans = [by_s[s]["answered"] for s in order]
    ref = [by_s[s]["refused"] for s in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    x = np.arange(len(order))
    ax1.bar(x, ans, color="#0F766E", label="Answered")
    ax1.bar(x, ref, bottom=ans, color="#D97706", label="Refused / Withheld")
    for i, (a, r) in enumerate(zip(ans, ref)):
        if a > 0:
            ax1.text(i, a / 2, str(a), ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        if r > 0:
            ax1.text(i, a + r / 2, str(r), ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.title() for s in order])
    ax1.set_ylim(0, 4.7)
    ax1.set_ylabel("Queries (of 4 per scenario)")
    ax1.legend(loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("Northport Demo Outcomes (n=16; Cov.=6.25%)")

    # Right panel: exact 10/16 native abstention attribution (9 challenging + 1 supported false = 10)
    cats = ["Native gen.\nabstain (10/16)\n9 chal. + D04", "On-topic\nconflict\n(D13–D15)", "Off-topic\nconflict FRR\n(D01, D03)", "Correct\nanswer\n(D02)"]
    ax2.bar([0], [9], color="#64748B", label="Challenging native (D05–12, D16)")
    ax2.bar([0], [1], bottom=[9], color="#F59E0B", label="False supported native (D04)")
    ax2.bar([1, 2, 3], [3, 2, 1], color=["#0F766E", "#DC2626", "#2563EB"])
    ax2.text(0, 10.18, "10", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    ax2.text(0, 4.5, "9", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax2.text(0, 9.5, "1", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=7.5)
    for xi, vi in [(1, 3), (2, 2), (3, 1)]:
        ax2.text(xi, vi + 0.18, str(vi), ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 11.4)
    ax2.set_ylabel("Number of Queries (Total = 16)")
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.legend(loc="upper right", fontsize=7.0)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("Decision Attribution (10/16 Native Gen. Abstain)")

    fig.suptitle("Figure 10. Independent End-to-End Live Demo Results (Phase 9A/9C, Tesla T4)", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig10_end_to_end_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    metrics = json.loads((ART / "phase7_metrics_summary.json").read_text(encoding="utf-8"))
    boot = json.loads((ART / "phase7_bootstrap_cis.json").read_text(encoding="utf-8"))
    addendum = json.loads((ART / "phase8b_statistical_addendum.json").read_text(encoding="utf-8"))
    p9c = json.loads((ART / "phase9c_metrics_summary.json").read_text(encoding="utf-8"))
    p10b = json.loads((ART / "phase10b_tie_aware_bootstrap_addendum.json").read_text(encoding="utf-8"))

    fig01_architecture()
    fig02_experimental_design()
    fig03_config_comparison(metrics)
    fig04_condition_abstention(metrics)
    fig05_risk_coverage(addendum)
    fig06_calibration_reliability(metrics, addendum)
    fig07_ablation_comparison(metrics, addendum)
    fig08_bootstrap_forest(boot, p10b)
    fig09_failure_taxonomy()
    fig10_end_to_end_results(p9c)
    created = sorted(p.name for p in OUT.glob("fig*.png"))
    print(f"Generated {len(created)} figures in {OUT}:")
    for name in created:
        print(" -", name)


if __name__ == "__main__":
    main()
