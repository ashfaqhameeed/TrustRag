"""Phase 11A reproducible post-hoc statistical addendum (read-only over raw artifacts).

Recomputes directly from ``experiments/artifacts/phase7_controlled_1200.jsonl`` and
``data/benchmarks/test/test_v1_2_evaluation_rubric.json``:
- Always Refuse analytical baseline
- Balanced decision accuracy across Always Refuse and C1–C6
- Absolute proxy-correct served answer counts & C2 vs. C3 utility trade-off
- Case-level vs. passage-pair-level Conflict F1 audit
- Counterfactual native-abstention inclusion audit for matched-coverage analysis

All QA correctness quantities remain automated rubric-alias proxies
(``human_verified=false``, ``confirmatory=false``).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_phase7_results import annotate_proxy_labels  # noqa: E402

from trustrag.evaluation.controlled_runner import ALL_SIX_CONFIGS  # noqa: E402
from trustrag.evaluation.study_analysis import assert_no_mock_records  # noqa: E402

RESULTS_PATH = REPO_ROOT / "experiments/artifacts/phase7_controlled_1200.jsonl"
RUBRIC_PATH = REPO_ROOT / "data/benchmarks/test/test_v1_2_evaluation_rubric.json"
OUT_PATH = REPO_ROOT / "experiments/artifacts/phase11a_posthoc_statistical_addendum.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6)}


def _canonical_pair(pair: Any) -> tuple[str, str] | None:
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        a, b = str(pair[0]), str(pair[1])
        return (a, b) if a <= b else (b, a)
    if isinstance(pair, dict):
        a = pair.get("chunk_a_id") or pair.get("chunk_id_a") or pair.get("source_a") or pair.get("a")
        b = pair.get("chunk_b_id") or pair.get("chunk_id_b") or pair.get("source_b") or pair.get("b")
        if a is not None and b is not None:
            sa, sb = str(a), str(b)
            return (sa, sb) if sa <= sb else (sb, sa)
    return None


def compute_always_refuse_baseline(total: int = 200, n_complete: int = 50, n_abstain_gold: int = 150) -> dict[str, Any]:
    tp, fp, fn, tn = n_abstain_gold, n_complete, 0, 0
    ref_p = tp / (tp + fp)
    ref_r = tp / (tp + fn)
    ref_f1 = 2 * ref_p * ref_r / (ref_p + ref_r)
    frr = fp / n_complete
    balanced_acc = 0.5 * ((1.0 - frr) + ref_r)
    return {
        "config_id": "ALWAYS_REFUSE_ANALYTICAL",
        "n_total": total,
        "coverage": 0.0,
        "abstain_rate": 1.0,
        "served_answers_total": 0,
        "served_ev_supported_proxy_count": 0,
        "served_factual_proxy_count": 0,
        "served_complete_count": 0,
        "served_unanswerable_count": 0,
        "selective_accuracy": None,
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "refusal_precision": round(ref_p, 6),
        "refusal_recall": round(ref_r, 6),
        "refusal_f1": round(ref_f1, 6),
        "false_refusal_rate": round(frr, 6),
        "balanced_decision_accuracy": round(balanced_acc, 6),
        "note": (
            "Analytical zero-coverage baseline. Achieves higher refusal F1 (0.857143) than C3 "
            "solely because 75% (150/200) of scenarios belong to the abstain class; balanced "
            "decision accuracy equals chance (0.50) and absolute answer utility is 0."
        ),
    }


def compute_config_posthoc(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    tp = sum(1 for r in recs if r["should_abstain_gold"] and r["abstained"])
    fp = sum(1 for r in recs if (not r["should_abstain_gold"]) and r["abstained"])
    fn = sum(1 for r in recs if r["should_abstain_gold"] and (not r["abstained"]))
    tn = sum(1 for r in recs if (not r["should_abstain_gold"]) and (not r["abstained"]))

    n_ans_gold = tn + fp
    n_abs_gold = tp + fn
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    p_sum = ref_p + ref_r
    ref_f1 = 2 * ref_p * ref_r / p_sum if p_sum else 0.0
    frr = fp / n_ans_gold if n_ans_gold else 0.0
    tnr_complete = tn / n_ans_gold if n_ans_gold else 0.0
    balanced_acc = 0.5 * (tnr_complete + ref_r)

    answered = [r for r in recs if not r["abstained"]]
    served_ev_count = sum(1 for r in answered if r["proxy_served_evidence_supported_correct"] == 1)
    served_fac_count = sum(1 for r in answered if r["proxy_served_factual_correct"] == 1)
    served_complete = sum(1 for r in answered if r["condition"] == "complete")
    served_unans = sum(1 for r in answered if r["should_abstain_gold"])
    cand_ev_count = sum(1 for r in recs if r["proxy_candidate_evidence_supported_correct"] == 1)
    cand_fac_count = sum(1 for r in recs if r["proxy_candidate_factual_correct"] == 1)
    native_abs_count = sum(1 for r in recs if r["prompt_abstained"])

    # Case-level Conflict F1 (matches analyze_phase7_results.py)
    c_tp = c_fp = c_fn = 0
    # Passage-pair-level Conflict F1 (against conflict_pairs_gold)
    p_tp = p_fp = p_fn = 0
    pair_available_cases = 0
    for r in recs:
        gold_c = r["condition"] == "contradictory"
        vs = r.get("verification_summary") or {}
        pred_c = bool(vs.get("has_conflict")) or r["status"] == "REFUSE_CONFLICTING_SOURCES"
        if gold_c and pred_c:
            c_tp += 1
        elif (not gold_c) and pred_c:
            c_fp += 1
        elif gold_c and (not pred_c):
            c_fn += 1

        gold_pairs = {_canonical_pair(p) for p in (r.get("conflict_pairs_gold") or [])}
        gold_pairs.discard(None)
        raw_pred_pairs = r.get("conflict_pairs")
        if raw_pred_pairs is not None:
            pair_available_cases += 1
            pred_pairs = set()
            for p in raw_pred_pairs:
                if isinstance(p, dict):
                    if p.get("is_contradiction", p.get("is_conflict", True)):
                        cp = _canonical_pair(p)
                        if cp is not None:
                            pred_pairs.add(cp)
                else:
                    cp = _canonical_pair(p)
                    if cp is not None:
                        pred_pairs.add(cp)
            p_tp += len(gold_pairs & pred_pairs)
            p_fp += len(pred_pairs - gold_pairs)
            p_fn += len(gold_pairs - pred_pairs)

    return {
        "config_id": str(recs[0]["config_id"]),
        "n_total": n,
        "coverage": round(len(answered) / n, 6),
        "abstain_rate": round((n - len(answered)) / n, 6),
        "native_prompt_abstentions": native_abs_count,
        "served_answers_total": len(answered),
        "served_complete_count": served_complete,
        "served_unanswerable_count": served_unans,
        "served_ev_supported_proxy_count": served_ev_count,
        "served_factual_proxy_count": served_fac_count,
        "served_ev_supported_proxy_rate_of_answered": round(served_ev_count / len(answered), 6) if answered else None,
        "served_ev_supported_proxy_rate_of_all_200": round(served_ev_count / n, 6),
        "served_factual_proxy_rate_of_answered": round(served_fac_count / len(answered), 6) if answered else None,
        "candidate_ev_supported_proxy_count_all_200": cand_ev_count,
        "candidate_factual_proxy_count_all_200": cand_fac_count,
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "n_complete_gold": n_ans_gold,
        "n_abstain_gold": n_abs_gold,
        "refusal_precision": round(ref_p, 6),
        "refusal_recall": round(ref_r, 6),
        "refusal_f1": round(ref_f1, 6),
        "false_refusal_rate": round(frr, 6),
        "complete_recall_tnr": round(tnr_complete, 6),
        "balanced_decision_accuracy": round(balanced_acc, 6),
        "conflict_f1_case_level": _prf(c_tp, c_fp, c_fn),
        "conflict_f1_pair_level": {
            **_prf(p_tp, p_fp, p_fn),
            "cases_with_conflict_pairs_field": pair_available_cases,
            "note": (
                "Evaluated directly against conflict_pairs_gold using canonical unordered "
                "chunk-ID pairs on records exposing conflict_pairs."
            ),
        },
    }


def audit_matched_coverage_native_abstentions(
    by_cfg: dict[str, list[dict[str, Any]]],
    targets: tuple[float, ...] = (0.25, 0.35, 0.425, 0.50, 0.75, 1.00),
) -> dict[str, dict[str, Any]]:
    """Audit whether matched-coverage slices include counterfactual native abstentions."""
    out: dict[str, dict[str, Any]] = {}
    for cid in ALL_SIX_CONFIGS:
        recs = by_cfg[cid]
        eligible = sorted(
            [
                (
                    r["confidence_for_eval"],
                    r["example_id"],
                    int(r["proxy_candidate_evidence_supported_correct"]),
                    bool(r["prompt_abstained"]),
                )
                for r in recs
            ],
            key=lambda t: (-t[0], t[1]),
        )
        n = len(eligible)
        per_t: dict[str, Any] = {}
        for tgt in targets:
            k = max(1, min(n, int(round(tgt * n))))
            cutoff = eligible[k - 1][0]
            above = [t for t in eligible if t[0] > cutoff + 1e-12]
            at_cut = [t for t in eligible if abs(t[0] - cutoff) <= 1e-12]
            need = k - len(above)
            native_above = sum(1 for t in above if t[3])
            native_at_cut = sum(1 for t in at_cut if t[3])
            native_selected_sorted = sum(1 for t in eligible[:k] if t[3])
            expected_native = native_above + (need * native_at_cut / len(at_cut) if (at_cut and need > 0) else 0.0)
            per_t[f"{tgt:.3f}"] = {
                "k": k,
                "cutoff_confidence": round(cutoff, 6),
                "native_abstentions_in_sorted_top_k": native_selected_sorted,
                "expected_native_abstentions_under_tie_avg": round(expected_native, 4),
                "native_abstentions_above_cutoff": native_above,
                "native_abstentions_tied_at_cutoff": native_at_cut,
                "tied_total_at_cutoff": len(at_cut),
                "includes_counterfactual_native_abstentions": expected_native > 0.0,
            }
        out[cid] = per_t
    return out


def main() -> None:
    raw_lines = [line for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    payloads = [json.loads(line)["payload"] for line in raw_lines]
    assert_no_mock_records(payloads)
    assert len(payloads) == 1200

    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    annotated = annotate_proxy_labels(payloads, rubric["questions"])

    by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in annotated:
        by_cfg[r["config_id"]].append(r)

    always_refuse = compute_always_refuse_baseline()
    cfg_stats = {cid: compute_config_posthoc(by_cfg[cid]) for cid in ALL_SIX_CONFIGS}

    c2 = cfg_stats["C2_prompt_abstention_rag"]
    c3 = cfg_stats["C3_trustrag_full"]
    utility_tradeoff = {
        "C2_served_ev_supported_proxy_count": c2["served_ev_supported_proxy_count"],
        "C2_served_total": c2["served_answers_total"],
        "C2_served_factual_proxy_count": c2["served_factual_proxy_count"],
        "C2_unanswerable_answered_count": c2["served_unanswerable_count"],
        "C3_served_ev_supported_proxy_count": c3["served_ev_supported_proxy_count"],
        "C3_served_total": c3["served_answers_total"],
        "C3_served_factual_proxy_count": c3["served_factual_proxy_count"],
        "C3_unanswerable_answered_count": c3["served_unanswerable_count"],
        "delta_C3_minus_C2_ev_supported_proxy_served": c3["served_ev_supported_proxy_count"] - c2["served_ev_supported_proxy_count"],
        "delta_C3_minus_C2_factual_proxy_served": c3["served_factual_proxy_count"] - c2["served_factual_proxy_count"],
        "delta_C3_minus_C2_unanswerable_answered": c3["served_unanswerable_count"] - c2["served_unanswerable_count"],
        "delta_C3_minus_C2_total_served": c3["served_answers_total"] - c2["served_answers_total"],
    }

    mc_audit = audit_matched_coverage_native_abstentions(by_cfg)

    payload = {
        "schema_version": "phase11a_posthoc_statistical_addendum_v1",
        "human_verified": False,
        "confirmatory": False,
        "proxy_label_disclaimer": (
            "All factual and evidence-supported answer counts/rates are automated rubric-alias "
            "proxies (not independently human-verified accuracy or hallucination rates)."
        ),
        "source_artifacts_sha256": {
            "phase7_controlled_1200.jsonl": _sha256(RESULTS_PATH),
            "test_v1_2_evaluation_rubric.json": _sha256(RUBRIC_PATH),
        },
        "always_refuse_baseline": always_refuse,
        "metrics_by_config": cfg_stats,
        "c2_vs_c3_absolute_utility_tradeoff": utility_tradeoff,
        "matched_coverage_native_abstention_audit": mc_audit,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print("\nBalanced Decision Accuracy & Absolute Counts:")
    print(
        f"  ALWAYS_REFUSE: cov=0.000, ref_F1={always_refuse['refusal_f1']:.6f}, "
        f"FRR={always_refuse['false_refusal_rate']:.4f}, bal_acc={always_refuse['balanced_decision_accuracy']:.6f}"
    )
    for cid in ALL_SIX_CONFIGS:
        s = cfg_stats[cid]
        print(
            f"  {cid[:2]}: cov={s['coverage']:.3f} ({s['served_answers_total']}/200), "
            f"ev_ok={s['served_ev_supported_proxy_count']}/{s['served_answers_total']}, "
            f"fac_ok={s['served_factual_proxy_count']}/{s['served_answers_total']}, "
            f"ref_F1={s['refusal_f1']:.6f}, FRR={s['false_refusal_rate']:.4f}, "
            f"bal_acc={s['balanced_decision_accuracy']:.6f}, "
            f"cF1_case={s['conflict_f1_case_level']['f1']:.4f}, "
            f"cF1_pair={s['conflict_f1_pair_level']['f1']:.4f}"
        )
    print("\nC2 vs C3 utility tradeoff:", json.dumps(utility_tradeoff))


if __name__ == "__main__":
    main()
