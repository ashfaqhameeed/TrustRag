"""Reproducible audit script for Phase 9C end-to-end Colab T4 artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "experiments/artifacts"
DEMO16_PATH = ARTIFACTS / "phase9a_end_to_end_demo_16.jsonl"
DEMO16_SUMMARY_PATH = ARTIFACTS / "phase9a_end_to_end_demo_16_summary.json"
CUSTOM_PATH = ARTIFACTS / "phase9a_custom_query_result.json"
OUT_JSON_PATH = ARTIFACTS / "phase9c_metrics_summary.json"

EXPECTED_HASHES = {
    "phase9a_custom_query_result.json": "43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84",
    "phase9a_end_to_end_demo_16.jsonl": "e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020",
    "phase9a_end_to_end_demo_16_summary.json": "856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _temp_calibrated_conf(raw_risk: float, temperature: float = 0.371535) -> float:
    p = min(max(raw_risk, 1e-6), 1.0 - 1e-6)
    logit = math.log(p / (1.0 - p))
    cal_risk = 1.0 / (1.0 + math.exp(-logit / temperature))
    return round(1.0 - cal_risk, 6)


def main() -> None:
    hashes: dict[str, str] = {}
    for name, expected in EXPECTED_HASHES.items():
        actual = sha256_file(ARTIFACTS / name)
        assert actual == expected, f"Hash mismatch for {name}: {actual} != {expected}"
        hashes[name] = actual

    rows = [
        json.loads(line)
        for line in DEMO16_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = json.loads(DEMO16_SUMMARY_PATH.read_text(encoding="utf-8"))
    custom = json.loads(CUSTOM_PATH.read_text(encoding="utf-8"))

    assert len(rows) == 16
    assert sum(1 for r in rows if r.get("is_mock")) == 0
    assert custom.get("is_mock") is False

    by_scenario: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    retrieval_latencies: list[float] = []
    per_case: list[dict[str, Any]] = []
    for r in rows:
        scen = str(r["scenario"])
        entry = by_scenario.setdefault(
            scen,
            {"n": 0, "answered": 0, "refused": 0, "statuses": {}, "expected_doc_hit_top4": 0, "expected_doc_total": 0},
        )
        entry["n"] += 1
        if r["abstained"]:
            entry["refused"] += 1
        else:
            entry["answered"] += 1
        st = str(r["status"])
        entry["statuses"][st] = entry["statuses"].get(st, 0) + 1

        exp_docs = set(r.get("expected_doc_ids") or [])
        got_docs = [p["doc_id"] for p in r["retrieved_passages"]]
        exp_hit: bool | None = None
        if exp_docs:
            entry["expected_doc_total"] += 1
            exp_hit = exp_docs.issubset(set(got_docs))
            if exp_hit:
                entry["expected_doc_hit_top4"] += 1

        t_e2e = float(r["timings_ms"]["end_to_end_query_ms"])
        t_ret = float(r["timings_ms"]["total_retrieval_ms"])
        latencies.append(t_e2e)
        retrieval_latencies.append(t_ret)

        unc = r.get("uncertainty") or {}
        vs = r.get("verification_summary") or {}
        per_case.append(
            {
                "demo_id": r["demo_id"],
                "scenario": scen,
                "status": st,
                "abstained": bool(r["abstained"]),
                "expected_behavior": r["expected_behavior"],
                "expected_docs_all_in_top4": exp_hit,
                "top1_doc_id": got_docs[0] if got_docs else None,
                "max_conflict_score": vs.get("max_conflict_score"),
                "has_conflict": vs.get("has_conflict"),
                "unsupported_claim_rate": vs.get("unsupported_claim_rate"),
                "citation_correctness_rate": vs.get("citation_correctness_rate"),
                "raw_uncertainty": unc.get("raw_uncertainty"),
                "calibrated_confidence": unc.get("calibrated_confidence"),
                "end_to_end_ms": round(t_e2e, 2),
                "retrieval_ms": round(t_ret, 2),
            }
        )

    n_total = len(rows)
    n_answered = sum(1 for r in rows if not r["abstained"])
    n_refused = sum(1 for r in rows if r["abstained"])
    sup = by_scenario["supported"]
    supported_frr = sup["refused"] / sup["n"] if sup["n"] else 0.0

    # Counterfactual arithmetic check on DEMO01 (no mutation of frozen artifacts!)
    d01 = next(r for r in rows if r["demo_id"] == "DEMO01")
    d01_sig = d01["uncertainty"]["active_signals"]
    d01_wt = d01["uncertainty"]["active_weights"]
    d01_no_conflict_linear = round(
        d01_wt["evidence_sufficiency"] * d01_sig["evidence_sufficiency"]
        + d01_wt["claim_verification"] * d01_sig["claim_verification"]
        + d01_wt["citation_validity"] * d01_sig["citation_validity"],
        6,
    )
    d01_no_conflict_cal_conf = _temp_calibrated_conf(d01_no_conflict_linear, 0.371535)

    # Check exact native generator abstention counts (DEMO04 false + 9 challenging cases)
    native_abs_cases = [
        r["demo_id"]
        for r in rows
        if str(r.get("generated_candidate_text") or "").lstrip().startswith("INSUFFICIENT_EVIDENCE")
    ]
    native_abs_challenging = [
        r["demo_id"]
        for r in rows
        if r["scenario"] != "supported"
        and str(r.get("generated_candidate_text") or "").lstrip().startswith("INSUFFICIENT_EVIDENCE")
    ]
    native_abs_supported = [
        r["demo_id"]
        for r in rows
        if r["scenario"] == "supported"
        and str(r.get("generated_candidate_text") or "").lstrip().startswith("INSUFFICIENT_EVIDENCE")
    ]

    # Check whether off-topic conflicts appeared in incomplete/missing top-4 too
    off_topic_conflict_cases = [
        r["demo_id"]
        for r in rows
        if r["scenario"] in {"supported", "incomplete", "missing"}
        and (r.get("verification_summary") or {}).get("has_conflict")
    ]
    supported_refused_by_off_topic_conflict = [
        r["demo_id"]
        for r in rows
        if r["scenario"] == "supported" and r["status"] == "REFUSE_CONFLICTING_SOURCES"
    ]

    lat_sorted = sorted(latencies)
    out = {
        "schema_version": "phase9c_end_to_end_audit_v1",
        "human_verified": False,
        "confirmatory": False,
        "evaluation_track": "end_to_end_live_demo_separate_from_phase7",
        "source_artifacts_sha256": hashes,
        "provenance": {
            "git_commit": summary.get("git_commit"),
            "git_dirty": summary.get("git_dirty"),
            "retrieval_method": summary.get("retrieval_method"),
            "use_reranker": summary.get("use_reranker"),
            "gpu_name": summary["hardware_after_run"]["gpu_name"],
            "torch_version": summary["hardware_after_run"]["torch_version"],
            "generator_model": custom["provenance"]["generator_model"],
            "nli_model": custom["provenance"]["nli_model"],
            "embedding_model": custom["provenance"]["embedding_model"],
            "frozen_manifest_sha256": custom["provenance"]["frozen_manifest_sha256"],
            "is_mock": False,
        },
        "demo_16_metrics": {
            "n_total": n_total,
            "n_answered": n_answered,
            "n_refused": n_refused,
            "overall_coverage": round(n_answered / n_total, 4),
            "overall_abstain_rate": round(n_refused / n_total, 4),
            "supported_false_refusal_rate": round(supported_frr, 4),
            "total_elapsed_s": summary["total_elapsed_s"],
            "mean_end_to_end_ms": round(sum(latencies) / len(latencies), 2),
            "median_end_to_end_ms": round(0.5 * (lat_sorted[7] + lat_sorted[8]), 2),
            "mean_retrieval_ms": round(sum(retrieval_latencies) / len(retrieval_latencies), 2),
            "by_scenario": by_scenario,
            "native_generator_abstentions_total": len(native_abs_cases),
            "native_generator_abstentions_cases": native_abs_cases,
            "native_generator_abstentions_challenging_count": len(native_abs_challenging),
            "native_generator_abstentions_challenging_cases": native_abs_challenging,
            "native_generator_abstentions_supported_count": len(native_abs_supported),
            "native_generator_abstentions_supported_cases": native_abs_supported,
            "off_topic_conflict_triggered_cases": off_topic_conflict_cases,
            "supported_refused_by_off_topic_conflict_cases": supported_refused_by_off_topic_conflict,
        },
        "supported_root_causes": {
            "DEMO01": {
                "primary_cause": "retrieval_pollution_off_topic_conflicting_pair",
                "off_topic_conflict_pair": ["np_ferry_spec_a", "np_ferry_spec_b"],
                "conflict_score_min": 0.9966,
                "secondary_cause": "meta_clause_citation_and_claim_verification_failure",
                "meta_clause_text": "This information can be found in [c1].",
                "counterfactual_linear_risk_without_conflict_signal": d01_no_conflict_linear,
                "counterfactual_cal_conf_without_conflict_signal": d01_no_conflict_cal_conf,
                "would_still_abstain_from_meta_clause_alone": (1.0 - d01_no_conflict_cal_conf) >= 0.30,
            },
            "DEMO02": {
                "primary_cause": "none_correct_answer_served",
                "retrieved_rank1": "np_shuttle_ops",
                "conflicts_detected": 0,
                "citation_valid": True,
                "calibrated_confidence": 0.999897,
            },
            "DEMO03": {
                "primary_cause": "retrieval_pollution_off_topic_conflicting_pair",
                "off_topic_conflict_pair": ["np_seed_vault_a", "np_seed_vault_b"],
                "conflict_score_min": 0.999,
                "secondary_cause": "spurious_claim_contradiction_flag_from_off_topic_context",
                "citation_valid": True,
                "claim_entailment": 0.9966,
                "claim_contradiction": 0.9668,
            },
            "DEMO04": {
                "primary_cause": "generator_false_native_abstention",
                "retrieved_rank1": "np_water_tower",
                "sufficiency_score": 0.95,
                "conflicts_detected": 0,
                "draft_started_with_insufficient_evidence": True,
                "note": "No conflict, no retrieval failure, no claim/citation failure; Qwen2.5-1.5B itself refused despite Rank-1 supporting passage.",
            },
        },
        "custom_solar_inverter_audit": {
            "question": custom["question"],
            "status": custom["status"],
            "abstained": custom["abstained"],
            "generated_candidate_text": custom["generated_candidate_text"],
            "conflict_score_min": custom["verification_summary"]["max_conflict_score"],
            "score_ab": custom["conflict_pairs"][0]["score_ab"],
            "score_ba": custom["conflict_pairs"][0]["score_ba"],
            "claim_status": custom["claim_verifications"][0]["status"],
            "claim_contradiction_prob": custom["claim_verifications"][0]["contradiction_prob"],
            "citation_correctness_rate": custom["verification_summary"]["citation_correctness_rate"],
            "raw_uncertainty": custom["uncertainty"]["raw_uncertainty"],
            "calibrated_confidence": custom["uncertainty"]["calibrated_confidence"],
            "end_to_end_latency_ms": custom["timings_ms"]["end_to_end_query_ms"],
            "retrieval_latency_ms": custom["timings_ms"]["total_retrieval_ms"],
            "gen_and_verify_latency_ms": custom["timings_ms"]["verification_and_generation_ms"],
            "draft_prevented_from_served_answer": ("5 years" not in custom["served_answer"] and "10 years" not in custom["served_answer"]),
        },
        "per_case_summary": per_case,
    }
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved:", OUT_JSON_PATH)
    print(json.dumps(out["demo_16_metrics"], indent=2))
    print("DEMO01 counterfactual:", out["supported_root_causes"]["DEMO01"])
    print("Custom:", json.dumps(out["custom_solar_inverter_audit"], indent=2))


if __name__ == "__main__":
    main()
