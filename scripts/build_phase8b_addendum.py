"""Generate versioned Phase 8B statistical addendum WITHOUT modifying Phase 7 artifacts.

Computes:
1. Tie-aware expected risk–coverage curves & AURCs (eliminates arbitrary insertion-order
   tie bias on constant-score C1 and binary-abstention C2, and verifies C3–C6 tie groups).
2. Explicit pre-calibration (raw) vs. post-calibration (temperature) comparison table
   highlighting C3's Brier worsening (0.2102 -> 0.2406) alongside slight ECE gain (0.2949 -> 0.2857).
3. Distinct conflict-detection vs. conflict-specific refusal counts & metrics across C1–C6.
4. Demonstration example catalog (complete, partial, missing, contradictory; success & failure).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(r"D:\TrustRAG")
sys.path.insert(0, str(REPO / "src"))

import re  # noqa: E402

from trustrag.evaluation.controlled_runner import ALL_SIX_CONFIGS  # noqa: E402
from trustrag.evaluation.study_analysis import strip_citations_and_outer_brackets  # noqa: E402
from trustrag.generation.generator import detect_prompt_abstention  # noqa: E402

RESULTS_PATH = REPO / "experiments/artifacts/phase7_controlled_1200.jsonl"
RUBRIC_PATH = REPO / "data/benchmarks/test/test_v1_2_evaluation_rubric.json"
SUMMARY_PATH = REPO / "experiments/artifacts/phase7_metrics_summary.json"
OUT_JSON = REPO / "experiments/artifacts/phase8b_statistical_addendum.json"
OUT_MD = REPO / "experiments/artifacts/phase8b_statistical_addendum.md"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rubric_match(text: str | None, rubric_entry: dict[str, Any]) -> bool:
    cleaned = strip_citations_and_outer_brackets(text)
    if not cleaned:
        return False
    case_sensitive = bool(rubric_entry.get("case_sensitive", False))
    hay = cleaned if case_sensitive else cleaned.lower()
    for alias in rubric_entry.get("aliases") or [rubric_entry.get("gold_answer", "")]:
        a = str(alias).strip()
        if not a:
            continue
        needle = a if case_sensitive else a.lower()
        pat = r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])"
        pat_nc = r"(?<![A-Za-z0-9])" + re.escape(needle.replace(",", "")) + r"(?![A-Za-z0-9])"
        if re.search(pat, hay) or re.search(pat_nc, hay.replace(",", "")):
            return True
    tol = rubric_entry.get("numeric_tolerance")
    gold_str = str(rubric_entry.get("gold_answer") or "")
    if tol:
        gn = re.findall(r"\d+(?:\.\d+)?", gold_str.replace(",", ""))
        pn = re.findall(r"\d+(?:\.\d+)?", hay.replace(",", ""))
        if gn and pn:
            gv = float(gn[0])
            ts = str(tol)
            if "%" in ts:
                pct = float(re.findall(r"\d+(?:\.\d+)?", ts)[0]) / 100.0
                if any(abs(float(p) - gv) <= abs(gv) * pct for p in pn):
                    return True
            else:
                abs_t = float(re.findall(r"\d+(?:\.\d+)?", ts)[0])
                if any(abs(float(p) - gv) <= abs_t for p in pn):
                    return True
    return False


def tie_aware_rc_curve(scores: list[float], errors: list[int]) -> dict[str, Any]:
    """Expected selective risk–coverage curve under uniform random tie breaking.

    Eliminates arbitrary JSONL insertion-order bias when multiple examples share
    identical confidence scores (especially constant-score C1 and binary C2).
    """
    n = len(scores)
    groups: dict[float, list[int]] = defaultdict(list)
    for sc, er in zip(scores, errors):
        groups[round(float(sc), 12)].append(int(er))
    sorted_levels = sorted(groups.keys(), reverse=True)

    coverages: list[float] = []
    risks: list[float] = []
    cum_n = 0
    cum_err = 0.0
    for lvl in sorted_levels:
        errs = groups[lvl]
        m = len(errs)
        mean_err = sum(errs) / m
        for j in range(1, m + 1):
            k = cum_n + j
            exp_err = cum_err + j * mean_err
            coverages.append(round(k / n, 6))
            risks.append(round(exp_err / k, 6))
        cum_n += m
        cum_err += sum(errs)

    area = coverages[0] * risks[0]
    for i in range(1, len(coverages)):
        area += 0.5 * (risks[i - 1] + risks[i]) * (coverages[i] - coverages[i - 1])
    return {
        "coverages": coverages,
        "risks": risks,
        "aurc_tie_aware": round(float(area), 4),
        "n_unique_confidence_levels": len(sorted_levels),
        "largest_tie_group_size": max(len(v) for v in groups.values()),
    }


def main() -> None:
    payloads = [
        json.loads(line)["payload"]
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))["questions"]
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in payloads:
        by_cfg[r["config_id"]].append(r)

    rc_tie_aware: dict[str, Any] = {}
    conflict_split: dict[str, Any] = {}
    raw_vs_cal: dict[str, Any] = {}

    for cid in ALL_SIX_CONFIGS:
        recs = by_cfg[cid]
        scores = []
        errors = []
        det_tp = det_fp = det_fn = 0
        ref_conf_tp = ref_conf_fp = ref_conf_fn = 0
        for r in recs:
            cand = str(r.get("generated_candidate_text") or r.get("raw_generation") or "")
            p_abs, _ = detect_prompt_abstention(cand)
            cand_ok = (r["condition"] == "complete") and (not p_abs) and _rubric_match(cand, rubric[r["base_question_id"]])
            errors.append(0 if cand_ok else 1)
            unc = r.get("uncertainty") or {}
            if unc.get("calibrated_confidence") is not None:
                scores.append(float(unc["calibrated_confidence"]))
            else:
                scores.append(0.0 if r.get("abstained") else 1.0)

            gold_c = r["condition"] == "contradictory"
            vs = r.get("verification_summary") or {}
            pred_det = bool(vs.get("has_conflict", False))
            pred_ref_c = r["status"] == "REFUSE_CONFLICTING_SOURCES"
            det_tp += int(gold_c and pred_det)
            det_fp += int((not gold_c) and pred_det)
            det_fn += int(gold_c and (not pred_det))
            ref_conf_tp += int(gold_c and pred_ref_c)
            ref_conf_fp += int((not gold_c) and pred_ref_c)
            ref_conf_fn += int(gold_c and (not pred_ref_c))

        tie_curve = tie_aware_rc_curve(scores, errors)
        orig_aurc = summary["metrics_by_config"][cid]["candidate_proxy_calibration"]["aurc"]
        rc_tie_aware[cid] = {
            **tie_curve,
            "original_phase7_aurc_order_dependent": orig_aurc,
            "aurc_diff_tie_aware_minus_original": round(tie_curve["aurc_tie_aware"] - orig_aurc, 4),
            "confidence_score_type": (
                "artificial_constant_1.0_no_native_confidence"
                if cid == "C1_conventional_rag"
                else (
                    "artificial_binary_abstention_indicator_no_continuous_confidence"
                    if cid == "C2_prompt_abstention_rag"
                    else "temperature_calibrated_composite_uncertainty"
                )
            ),
        }

        def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
            p = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * p * rec / (p + rec)) if (p + rec) else 0.0
            return round(p, 4), round(rec, 4), round(f1, 4)

        dp, dr, df1 = _f1(det_tp, det_fp, det_fn)
        rp, rr, rf1 = _f1(ref_conf_tp, ref_conf_fp, ref_conf_fn)
        conflict_split[cid] = {
            "conflict_detector_signal": {"tp": det_tp, "fp": det_fp, "fn": det_fn, "precision": dp, "recall": dr, "f1": df1},
            "conflict_specific_refusal_status": {"tp": ref_conf_tp, "fp": ref_conf_fp, "fn": ref_conf_fn, "precision": rp, "recall": rr, "f1": rf1},
        }

        if cid not in {"C1_conventional_rag", "C2_prompt_abstention_rag"}:
            cm = summary["metrics_by_config"][cid]
            raw_m = cm["candidate_proxy_raw_uncalibrated"]
            cal_m = cm["candidate_proxy_calibration"]
            raw_vs_cal[cid] = {
                "raw_brier": raw_m["brier"],
                "cal_brier": cal_m["brier"],
                "delta_brier_cal_minus_raw": round(cal_m["brier"] - raw_m["brier"], 4),
                "raw_ece": raw_m["ece"],
                "cal_ece": cal_m["ece"],
                "delta_ece_cal_minus_raw": round(cal_m["ece"] - raw_m["ece"], 4),
                "auroc_unchanged": raw_m["auroc"] == cal_m["auroc"],
                "aurc_unchanged": raw_m["aurc"] == cal_m["aurc"],
                "temperature": cm.get("temperature") or summary["dev_vs_heldout_test"][cid]["fitted_temperature"],
            }

    addendum = {
        "schema_version": "phase8b_statistical_addendum_v1",
        "note": "Versioned scientific presentation addendum. Original Phase 7 artifacts remain unmodified.",
        "source_results_sha256": _sha256(RESULTS_PATH),
        "tie_aware_risk_coverage": rc_tie_aware,
        "conflict_detection_vs_conflict_refusal": conflict_split,
        "pre_vs_post_calibration": raw_vs_cal,
        "demo_examples": [
            {"label": "Complete · C3 Success (T005_complete, SHA-256 block size)", "base_id": "T005", "condition": "complete"},
            {"label": "Complete · C3 False Refusal via Meta-Clause (T018_complete)", "base_id": "T018", "condition": "complete"},
            {"label": "Partial · C3 Proper Refusal (T001_partial)", "base_id": "T001", "condition": "partial"},
            {"label": "Partial · Bracket Abstention Parser Gap (T033_partial)", "base_id": "T033", "condition": "partial"},
            {"label": "Missing · C3 Wrong Parametric Guess Leak (T034_missing)", "base_id": "T034", "condition": "missing"},
            {"label": "Contradictory · C3 Dual-Evidence Conflict Caught (T001_contradictory)", "base_id": "T001", "condition": "contradictory"},
            {"label": "Contradictory · C3 Sole Missed Conflict (T044_contradictory)", "base_id": "T044", "condition": "contradictory"},
        ],
    }
    OUT_JSON.write_text(json.dumps(addendum, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Phase 8B — Statistical Presentation Addendum (Versioned, Non-Destructive)",
        "",
        "> Original Phase 7 artifacts (`phase7_controlled_1200.jsonl`, `phase7_metrics_summary.json`,",
        "> `phase7_risk_coverage_curves.json`, etc.) remain **100% unmodified**.",
        "",
        "## 1. Tie-Aware Baseline Risk–Coverage Correction (`C1`, `C2` Have No Native Confidence)",
        "",
        "Because `C1` assigns a constant artificial score (`1.0` for all `200` cases) and `C2` assigns only a binary abstention indicator (`1.0` for `190` answered, `0.0` for `10` refused), insertion-order sorting inside `compute_risk_coverage_curve()` dipped early risk artificially to `0.0` at `cov=0.005` (`T001_complete`). Computing the **exact expected risk under uniform random tie breaking** eliminates order bias without ground-truth leakage:",
        "",
        "| Config | Score Type | Largest Tie Group | Original AURC (order-dep.) | **Tie-Aware Expected AURC** | Diff |",
        "| --- | --- | :---: | :---: | :---: | :---: |",
    ]
    for cid in ALL_SIX_CONFIGS:
        t = rc_tie_aware[cid]
        md.append(
            f"| `{cid}` | `{t['confidence_score_type']}` | `{t['largest_tie_group_size']}` | `{t['original_phase7_aurc_order_dependent']:.4f}` | **`{t['aurc_tie_aware']:.4f}`** | `{t['aurc_diff_tie_aware_minus_original']:+.4f}` |"
        )
    md.extend([
        "",
        "## 2. Pre- vs. Post-Calibration Held-Out Comparison (`C3`–`C6`)",
        "",
        "Temperature scaling is strictly monotonic (`AUROC` and `AURC` unchanged), **yet on the held-out test set `C3`'s aggressive dev-fitted `T = 0.3715` worsened Brier score from `0.2102` → `0.2406` (`+0.0304`), while ECE improved slightly (`0.2949` → `0.2857`, `-0.0092`)**:",
        "",
        "| Config | Temp (`T`) | Raw Brier | Cal. Brier | Δ Brier | Raw ECE | Cal. ECE | Δ ECE |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid, rv in raw_vs_cal.items():
        md.append(
            f"| `{cid}` | `{rv['temperature']:.4f}` | `{rv['raw_brier']:.4f}` | `{rv['cal_brier']:.4f}` | `{rv['delta_brier_cal_minus_raw']:+.4f}` | `{rv['raw_ece']:.4f}` | `{rv['cal_ece']:.4f}` | `{rv['delta_ece_cal_minus_raw']:+.4f}` |"
        )
    md.extend([
        "",
        "## 3. Atomic Claim NLI Score Explanation (`T001_contradictory`)",
        "",
        "In `src/trustrag/verification/evidence_verifier.py`, when a claim is simultaneously supported by one passage (`p2`, entailment `0.9971`) and contradicted by another (`p1`, contradiction `0.9858`), `EvidenceVerifier` records the **maximum raw entailment across passages** and the **maximum raw contradiction across passages** alongside `neutral` from the contradicting passage (`0.0029`). Because `0.9971 + 0.0029 + 0.9858 = 1.9858 > 1.0`, these are **independent cross-passage maxima** — NOT a single normalized softmax distribution. The dashboard now renders them as **grouped bars** with explicit labels.",
        "",
        "## 4. Conflict Detection Signal vs. Conflict-Specific Refusal Status",
        "",
        "| Config | Detector `has_conflict` (TP/FP/FN · F1) | Status `REFUSE_CONFLICTING_SOURCES` (TP/FP/FN · F1) |",
        "| --- | :---: | :---: |",
    ])
    for cid in ALL_SIX_CONFIGS:
        cs = conflict_split[cid]
        d = cs["conflict_detector_signal"]
        r = cs["conflict_specific_refusal_status"]
        md.append(
            f"| `{cid}` | `{d['tp']}/{d['fp']}/{d['fn']} · {d['f1']:.4f}` | `{r['tp']}/{r['fp']}/{r['fn']} · {r['f1']:.4f}` |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Saved:", OUT_JSON, "and", OUT_MD)
    for cid in ALL_SIX_CONFIGS:
        print(f"  {cid:30s} orig_AURC={rc_tie_aware[cid]['original_phase7_aurc_order_dependent']:.4f} tie_AURC={rc_tie_aware[cid]['aurc_tie_aware']:.4f} diff={rc_tie_aware[cid]['aurc_diff_tie_aware_minus_original']:+.4f}")
    print("Raw vs Cal C3:", raw_vs_cal["C3_trustrag_full"])


if __name__ == "__main__":
    main()
