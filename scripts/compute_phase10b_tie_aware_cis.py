"""Phase 10B non-destructive addendum: corrected tie-aware paired bootstrap 95% CIs.

Resolves the discrepancy between Phase 8B tie-aware expected AURC values
(C1=0.7550, C2=0.7372, C3=0.4775, C4=0.4729, C5=0.5588, C6=0.6165) and the
historical Phase 7 order-dependent bootstrap CIs (where C1=0.7359, C2=0.7256).

Strictly preserves all 44 protected artifacts untouched and saves a new versioned
addendum: ``experiments/artifacts/phase10b_tie_aware_bootstrap_addendum.json``.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_phase7_results import annotate_proxy_labels  # noqa: E402

ART = REPO_ROOT / "experiments/artifacts"
RESULTS_PATH = ART / "phase7_controlled_1200.jsonl"
RUBRIC_PATH = REPO_ROOT / "data/benchmarks/test/test_v1_2_evaluation_rubric.json"
PHASE7_BOOT_PATH = ART / "phase7_bootstrap_cis.json"
PHASE8B_PATH = ART / "phase8b_statistical_addendum.json"
OUT_PATH = ART / "phase10b_tie_aware_bootstrap_addendum.json"

CFG_ORDER = [
    "C1_conventional_rag",
    "C2_prompt_abstention_rag",
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
]


def _score_for_config(rec: dict[str, Any], cid: str) -> float:
    """Return constructed baseline score (C1/C2) or calibrated confidence (C3-C6)."""
    if cid == "C1_conventional_rag":
        return 1.0  # Constructed constant baseline score (no native confidence)
    if cid == "C2_prompt_abstention_rag":
        return 0.0 if rec.get("abstained") else 1.0  # Constructed binary indicator
    unc = rec.get("uncertainty") or {}
    if unc.get("calibrated_confidence") is not None:
        return float(unc["calibrated_confidence"])
    if unc.get("raw_uncertainty") is not None:
        return max(0.0, min(1.0, 1.0 - float(unc["raw_uncertainty"])))
    return 0.0 if rec.get("abstained") else 1.0


def tie_aware_expected_aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    """Exact expected AURC matching Phase 8B (``round(sc, 12)`` + full [0, 1] area)."""
    n = len(scores)
    if n == 0:
        return 0.0
    errors = 1.0 - correct.astype(np.float64)
    buckets: dict[float, list[float]] = defaultdict(list)
    for s, e in zip(scores, errors):
        buckets[round(float(s), 12)].append(float(e))

    cum_err = 0.0
    risks = np.empty(n, dtype=np.float64)
    idx = 0
    for s in sorted(buckets.keys(), reverse=True):
        grp = buckets[s]
        g_size = len(grp)
        g_rate = sum(grp) / g_size
        for pos in range(1, g_size + 1):
            idx += 1
            risks[idx - 1] = (cum_err + pos * g_rate) / idx
        cum_err += sum(grp)
    covs = np.arange(1, n + 1, dtype=np.float64) / n
    area = float(covs[0] * risks[0] + np.trapezoid(risks, covs))
    return area


def main() -> None:
    raw_records = [
        json.loads(line).get("payload", json.loads(line))
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    raw_records = annotate_proxy_labels(raw_records, rubric["questions"])

    phase7_boot = json.loads(PHASE7_BOOT_PATH.read_text(encoding="utf-8"))
    phase8b = json.loads(PHASE8B_PATH.read_text(encoding="utf-8"))

    # Index records by (base_question_id, config_id) preserving 4 conditions per cluster
    by_q: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in raw_records:
        by_q[str(r["base_question_id"])][str(r["config_id"])].append(r)

    q_ids = sorted(by_q.keys())
    n_q = len(q_ids)
    assert n_q == 50

    score_mat: dict[str, np.ndarray] = {}
    corr_mat: dict[str, np.ndarray] = {}
    for cid in CFG_ORDER:
        s_rows = []
        c_rows = []
        for qid in q_ids:
            grp = sorted(by_q[qid][cid], key=lambda x: x["condition"])
            assert len(grp) == 4
            s_rows.append([_score_for_config(x, cid) for x in grp])
            c_rows.append([float(x["proxy_candidate_evidence_supported_correct"]) for x in grp])
        score_mat[cid] = np.asarray(s_rows, dtype=np.float64)
        corr_mat[cid] = np.asarray(c_rows, dtype=np.float64)

    point_aurc = {
        cid: round(tie_aware_expected_aurc(score_mat[cid].ravel(), corr_mat[cid].ravel()), 4)
        for cid in CFG_ORDER
    }

    # Verify exact consistency with Phase 8B addendum
    p8b_aurc = {
        cid: phase8b["tie_aware_risk_coverage"][cid]["aurc_tie_aware"]
        for cid in CFG_ORDER
    }

    # 10,000 paired question-group bootstrap resamples (seed=42)
    rng = np.random.default_rng(42)
    n_boot = 10000
    draw_idx = rng.integers(0, n_q, size=(n_boot, n_q))

    comparators = [
        "C1_conventional_rag",
        "C2_prompt_abstention_rag",
        "C4_no_evidence_sufficiency",
        "C5_no_claim_verification",
        "C6_no_contradiction_detection",
    ]
    diffs: dict[str, list[float]] = {c: [] for c in comparators}

    for b in range(n_boot):
        idx = draw_idx[b]
        c3_val = tie_aware_expected_aurc(score_mat["C3_trustrag_full"][idx].ravel(), corr_mat["C3_trustrag_full"][idx].ravel())
        for comp in comparators:
            comp_val = tie_aware_expected_aurc(score_mat[comp][idx].ravel(), corr_mat[comp][idx].ravel())
            diffs[comp].append(c3_val - comp_val)

    paired_cis: dict[str, Any] = {}
    for comp in comparators:
        arr = np.asarray(diffs[comp], dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        short_key = f"C3_minus_{comp[:2]}"
        old_d = phase7_boot["paired_diff_95_cis"][short_key]["candidate_aurc"]
        paired_cis[short_key] = {
            "tie_aware_point_diff": round(point_aurc["C3_trustrag_full"] - point_aurc[comp], 4),
            "tie_aware_ci_low": round(float(lo), 4),
            "tie_aware_ci_high": round(float(hi), 4),
            "historical_phase7_point_diff": old_d["point_diff"],
            "historical_phase7_ci_low": old_d["ci_low"],
            "historical_phase7_ci_high": old_d["ci_high"],
            "delta_point_tie_aware_minus_phase7": round((point_aurc["C3_trustrag_full"] - point_aurc[comp]) - old_d["point_diff"], 4),
        }

    out = {
        "schema_version": "phase10b_tie_aware_bootstrap_addendum_v1",
        "note": (
            "Non-destructive addendum computing exact tie-aware expected AURC paired "
            "question-group bootstrap 95% CIs (10,000 resamples, seed=42). Original "
            "phase7_bootstrap_cis.json remains untouched."
        ),
        "n_clusters_base_questions": n_q,
        "n_resamples": n_boot,
        "seed": 42,
        "tie_aware_point_aurc": point_aurc,
        "phase8b_reference_aurc": p8b_aurc,
        "paired_diff_tie_aware_aurc_95_cis": paired_cis,
        "human_verified": False,
        "confirmatory": False,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved:", OUT_PATH)
    print("Point AURC (tie-aware):", point_aurc)
    print("Phase 8B ref AURC:     ", p8b_aurc)
    print("Paired CIs:")
    print(json.dumps(paired_cis, indent=2))


if __name__ == "__main__":
    main()
