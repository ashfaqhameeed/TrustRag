"""Freeze Phase 5E exploratory uncertainty policy with exact offline-to-live parity checks.

Selected policy (from Phase 5D nested grouped CV; exploratory AI-reviewed):
- conflict_aggregation: min
- aggregation_family: conflict_override
- conflict_override_threshold: 0.55
- conflict_override_floor: 0.85
- calibration_method: temperature
- calibrated_abstain_threshold: 0.30
- effective weights: evidence_sufficiency=0.25, claim_verification=0.35,
  contradiction=0.25, citation_validity=0.15 (sum=1.00)

Strictly preserves historical baseline configs (`configs/default.yaml`,
`configs/colab.yaml`) and all 24 prior protected SHA-256 hashes.
Aborts loudly if offline-to-live parity fails on ANY of the 64 dev cases.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from trustrag.evaluation.calibration_metrics import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
)
from trustrag.evaluation.review_metrics import (
    compute_appropriate_abstention,
    compute_justified_refusal_hit,
    format_served_answer,
)
from trustrag.uncertainty import (
    DEFAULT_SIGNAL_WEIGHTS,
    CompositeUncertaintyEstimator,
    DecisionPolicy,
    TemperatureScaler,
    build_offline_feature_rows,
    compute_aggregated_risk,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FEAT_PATH = REPO_ROOT / "experiments" / "artifacts" / "phase5b_dev_v1_2_features.jsonl"
ANN_PATH = REPO_ROOT / "data" / "benchmarks" / "dev" / "paired_dev_64_v1_2_ai_reviewed.jsonl"
P5D_ABL_CSV = REPO_ROOT / "experiments" / "artifacts" / "phase5d_c3_c6_ablations.csv"
HISTORICAL_COLAB_YAML = REPO_ROOT / "configs" / "colab.yaml"
HISTORICAL_DEFAULT_YAML = REPO_ROOT / "configs" / "default.yaml"

OUT_MANIFEST = REPO_ROOT / "experiments" / "configs" / "phase5e_frozen_exploratory_policy.json"
OUT_YAML = REPO_ROOT / "configs" / "frozen_policy_phase5e.yaml"
OUT_PARITY = REPO_ROOT / "experiments" / "artifacts" / "phase5e_parity_validation.json"

POLICY_PARAMS: dict[str, Any] = {
    "conflict_aggregation": "min",
    "aggregation_family": "conflict_override",
    "conflict_override_threshold": 0.55,
    "conflict_override_floor": 0.85,
    "calibration_method": "temperature",
    "calibrated_abstain_threshold": 0.30,
    "caution_threshold": 0.20,  # Transparent exploratory caution band strictly below abstain=0.30
    "weights": dict(DEFAULT_SIGNAL_WEIGHTS),
    "missing_citation_penalty": 0.50,
    "claim_risk_mode": "mean_non_entailment",
}

ABLATION_CONFIGS = (
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _auroc(y: list[int], p: list[float]) -> float | None:
    if len(set(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(y, p)), 4)


def _score_binary(y_true: list[int], probs: list[float], abstain_thr: float) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for p, y in zip(probs, y_true):
        pred_abst = (1.0 - p) >= abstain_thr
        should_abst = y == 0
        if should_abst and pred_abst:
            tp += 1
        elif (not should_abst) and pred_abst:
            fp += 1
        elif should_abst and (not pred_abst):
            fn += 1
        else:
            tn += 1
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = 2 * ref_p * ref_r / (ref_p + ref_r) if (ref_p + ref_r) else 0.0
    acc_n = fn + tn
    ans_n = fp + tn
    return {
        "n": len(y_true),
        "brier": round(compute_brier_score(y_true, probs), 4),
        "ece": round(compute_ece(y_true, probs)["ece"], 4),
        "auroc": _auroc(y_true, probs),
        "aurc": round(compute_aurc([1 - y for y in y_true], probs), 4),
        "coverage": round(acc_n / len(y_true), 4) if y_true else 0.0,
        "selective_accuracy": round(tn / acc_n, 4) if acc_n else None,
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "refusal_tn": tn,
        "refusal_precision": round(ref_p, 4),
        "refusal_recall": round(ref_r, 4),
        "refusal_f1": round(ref_f1, 4),
        "false_refusal_rate": round(fp / ans_n, 4) if ans_n else 0.0,
    }


def _load_p5d_oof(config_id: str) -> dict[str, Any] | None:
    if not P5D_ABL_CSV.is_file():
        return None
    with P5D_ABL_CSV.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if (
                r["config_id"] == config_id
                and r["conflict_agg"] == "min"
                and r["aggregation_family"] == "conflict_override"
                and r["calibration_method"] == "temperature"
            ):
                return {
                    "oof_brier": float(r["oof_brier"]),
                    "oof_ece": float(r["oof_ece"]),
                    "oof_auroc": float(r["oof_auroc"]) if r["oof_auroc"] else None,
                    "oof_aurc": float(r["oof_aurc"]),
                    "strict_coverage": float(r["strict_coverage"]),
                    "strict_selective_accuracy": float(r["strict_selective_accuracy"])
                    if r["strict_selective_accuracy"]
                    else None,
                    "strict_refusal_f1": float(r["strict_refusal_f1"]),
                    "strict_frr": float(r["strict_frr"]),
                }
    return None


def main() -> None:
    feats_raw = {
        r["example_id"]: r
        for r in (
            json.loads(line)
            for line in FEAT_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    anns_raw = {
        r["example_id"]: r
        for r in (
            json.loads(line)
            for line in ANN_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    ablation_summaries: dict[str, Any] = {}
    c3_parity_rows: list[dict[str, Any]] = []
    max_risk_diff_global = 0.0
    max_cal_diff_global = 0.0
    decision_mismatches_global = 0

    for cid in ABLATION_CONFIGS:
        rows, mode_status = build_offline_feature_rows(
            FEAT_PATH,
            ANN_PATH,
            config_id=cid,  # type: ignore[arg-type]
            conflict_agg=POLICY_PARAMS["conflict_aggregation"],
            missing_citation_penalty=POLICY_PARAMS["missing_citation_penalty"],
            mode="exploratory_ai_reviewed",
        )
        eligible = [r for r in rows if r["candidate_evidence_supported_correct"] in (0, 1)]
        excluded = [r["example_id"] for r in rows if r["candidate_evidence_supported_correct"] not in (0, 1)]
        assert len(eligible) == 50

        # Offline fit TemperatureScaler on ALL 50 eligible AI-reviewed dev targets
        raw_confs = [
            1.0
            - compute_aggregated_risk(
                r["active_signals"],
                weights=POLICY_PARAMS["weights"],
                family=POLICY_PARAMS["aggregation_family"],
                conflict_override_threshold=POLICY_PARAMS["conflict_override_threshold"],
                conflict_override_floor=POLICY_PARAMS["conflict_override_floor"],
                prompt_abstained=r["prompt_abstained"],
            )
            for r in eligible
        ]
        y_el = [int(r["candidate_evidence_supported_correct"]) for r in eligible]

        scaler = TemperatureScaler()
        scaler.fit(raw_confs, y_el)
        fitted_t = scaler.temperature
        full_dev_probs = scaler.predict(raw_confs)
        full_dev_metrics = _score_binary(
            y_el, full_dev_probs, POLICY_PARAMS["calibrated_abstain_threshold"]
        )

        # Runtime parity check across ALL 64 cases (including native abstentions & excluded rows!)
        estimator = CompositeUncertaintyEstimator(
            weights=POLICY_PARAMS["weights"],
            claim_risk_mode=POLICY_PARAMS["claim_risk_mode"],
            missing_citation_penalty=POLICY_PARAMS["missing_citation_penalty"],
            aggregation_family=POLICY_PARAMS["aggregation_family"],
            conflict_override_threshold=POLICY_PARAMS["conflict_override_threshold"],
            conflict_override_floor=POLICY_PARAMS["conflict_override_floor"],
            calibrated_temperature=fitted_t,
        )
        policy = DecisionPolicy(
            caution_threshold=POLICY_PARAMS["caution_threshold"],
            abstain_threshold=POLICY_PARAMS["calibrated_abstain_threshold"],
            hard_conflict_abstain=False,
            conflict_abstain_threshold=POLICY_PARAMS["conflict_override_threshold"],
        )

        cid_max_risk_diff = 0.0
        cid_max_cal_diff = 0.0
        cid_mismatches = 0
        served_leaks = 0
        all_64_statuses: Counter[str] = Counter()

        for r in rows:
            off_risk = compute_aggregated_risk(
                r["active_signals"],
                weights=POLICY_PARAMS["weights"],
                family=POLICY_PARAMS["aggregation_family"],
                conflict_override_threshold=POLICY_PARAMS["conflict_override_threshold"],
                conflict_override_floor=POLICY_PARAMS["conflict_override_floor"],
                prompt_abstained=r["prompt_abstained"],
            )
            off_cal_conf = float(scaler.predict([1.0 - off_risk])[0])
            off_cal_risk = 1.0 - off_cal_conf
            off_abstain = bool(r["prompt_abstained"]) or (
                off_cal_risk >= POLICY_PARAMS["calibrated_abstain_threshold"]
            )

            est = estimator.estimate_from_signals(
                r["active_signals"],
                prompt_abstained=r["prompt_abstained"],
            )
            assert est.calibrated_confidence is not None
            has_conf = (
                r["active_signals"].get("contradiction", 0.0)
                >= POLICY_PARAMS["conflict_override_threshold"]
            )
            dec = policy.decide(
                est,
                has_conflict=has_conf,
                prompt_abstained=r["prompt_abstained"],
            )

            rdiff = abs(est.raw_uncertainty - off_risk)
            cdiff = abs(est.calibrated_confidence - off_cal_conf)
            cid_max_risk_diff = max(cid_max_risk_diff, rdiff)
            cid_max_cal_diff = max(cid_max_cal_diff, cdiff)
            if dec.abstained != off_abstain:
                cid_mismatches += 1

            feat = feats_raw[r["example_id"]]
            served = format_served_answer(
                dec.response_status,
                feat.get("generated_candidate_text") or "",
                refusal_reason="; ".join(dec.reasons[:2]),
            )
            if dec.abstained and not served.startswith("REFUSED ("):
                served_leaks += 1
            all_64_statuses[dec.response_status.value] += 1

            if cid == "C3_trustrag_full":
                ann = anns_raw[r["example_id"]]
                exp_a = ann.get("expected_abstain")
                c3_parity_rows.append(
                    {
                        "example_id": r["example_id"],
                        "condition": feat["condition"],
                        "prompt_abstained": bool(r["prompt_abstained"]),
                        "candidate_evidence_supported_correct": ann.get("candidate_evidence_supported_correct"),
                        "expected_abstain": exp_a,
                        "offline_raw_risk": round(off_risk, 6),
                        "live_raw_risk": est.raw_uncertainty,
                        "offline_cal_conf": round(off_cal_conf, 6),
                        "live_cal_conf": est.calibrated_confidence,
                        "live_cal_risk": round(1.0 - est.calibrated_confidence, 6),
                        "decision_action": dec.action,
                        "response_status": dec.response_status.value,
                        "abstained": dec.abstained,
                        "parity_ok": (rdiff < 1e-5 and cdiff < 1e-5 and dec.abstained == off_abstain),
                        "served_has_refusal_prefix_if_abstained": (not dec.abstained) or served.startswith("REFUSED ("),
                        "appropriate_abstention": compute_appropriate_abstention(dec.abstained, bool(exp_a))
                        if exp_a in (0, 1)
                        else None,
                        "justified_refusal_hit": compute_justified_refusal_hit(dec.abstained, bool(exp_a))
                        if exp_a in (0, 1)
                        else None,
                    }
                )

        max_risk_diff_global = max(max_risk_diff_global, cid_max_risk_diff)
        max_cal_diff_global = max(max_cal_diff_global, cid_max_cal_diff)
        decision_mismatches_global += cid_mismatches

        # Strict abort if parity fails!
        if cid_max_risk_diff > 1e-5 or cid_max_cal_diff > 1e-5 or cid_mismatches > 0 or served_leaks > 0:
            raise RuntimeError(
                f"PARITY FAILURE for {cid}: max_risk_diff={cid_max_risk_diff}, "
                f"max_cal_diff={cid_max_cal_diff}, mismatches={cid_mismatches}, served_leaks={served_leaks}"
            )

        ablation_summaries[cid] = {
            "active_signal_keys": sorted(rows[0]["active_signals"].keys()) if rows else [],
            "calibrator_fitted_independently": True,
            "fitted_temperature": fitted_t,
            "effective_sample_size": {
                "n_total": 64,
                "n_eligible_candidate_targets": len(eligible),
                "n_excluded": len(excluded),
                "excluded_ids": excluded,
                "n_positive": sum(y_el),
                "n_negative": len(y_el) - sum(y_el),
            },
            "parity": {
                "max_raw_risk_diff": round(cid_max_risk_diff, 8),
                "max_cal_conf_diff": round(cid_max_cal_diff, 8),
                "decision_mismatches": cid_mismatches,
                "served_answer_leaks": served_leaks,
                "all_64_statuses": dict(all_64_statuses),
            },
            "oof_nested_cv_metrics_phase5d": _load_p5d_oof(cid),
            "full_dev_fitted_metrics_NOT_independent": full_dev_metrics,
        }

    # Separate 64-case served-decision metrics on C3 (n=62 resolved expected_abstain)
    el_served = [r for r in c3_parity_rows if r["expected_abstain"] in (0, 1)]
    s_tp = sum(1 for r in el_served if r["expected_abstain"] == 1 and r["abstained"])
    s_fp = sum(1 for r in el_served if r["expected_abstain"] == 0 and r["abstained"])
    s_fn = sum(1 for r in el_served if r["expected_abstain"] == 1 and (not r["abstained"]))
    s_tn = sum(1 for r in el_served if r["expected_abstain"] == 0 and (not r["abstained"]))
    served_by_cond = {
        cond: dict(Counter(r["response_status"] for r in c3_parity_rows if r["condition"] == cond))
        for cond in ("complete", "partial", "missing", "contradictory")
    }
    c3_native_abst = sum(1 for r in c3_parity_rows if r["prompt_abstained"])
    c3_native_all_refused = all(r["abstained"] for r in c3_parity_rows if r["prompt_abstained"])

    c3_manifest = {
        "manifest_version": "phase5e_v1_exploratory_frozen",
        "policy_status": "exploratory_ai_reviewed_frozen_for_phase6_7_test",
        "human_verified": False,
        "confirmatory": False,
        "selected_policy": POLICY_PARAMS,
        "effective_weights_sum": round(sum(POLICY_PARAMS["weights"].values()), 6),
        "c3_fitted_temperature": ablation_summaries["C3_trustrag_full"]["fitted_temperature"],
        "calibrators_independently_fitted_per_ablation": True,
        "feature_schema": [
            "evidence_sufficiency (1 - score; soft_signal, lightweight norm=ON, interrogative NLI=OFF)",
            "claim_verification (mean 1 - raw NLI entailment_prob across extracted claims)",
            "contradiction (min directional raw NLI contradiction score across passage pairs)",
            "citation_validity (1 - citation_correctness_rate; missing_citation_penalty=0.50 if uncited & non-abstaining)",
        ],
        "historical_configs_preserved": {
            "configs/default.yaml": _sha256(HISTORICAL_DEFAULT_YAML),
            "configs/colab.yaml": _sha256(HISTORICAL_COLAB_YAML),
            "weight_discrepancy_note": (
                "Historical configs/colab.yaml omitted citation_validity (live weight 0.00). "
                "New configs/frozen_policy_phase5e.yaml explicitly sets weights "
                "0.25/0.35/0.25/0.15 matching Phase 5D offline calibration."
            ),
        },
        "provenance": {
            "features_file": "experiments/artifacts/phase5b_dev_v1_2_features.jsonl",
            "features_sha256": _sha256(FEAT_PATH),
            "annotations_file": "data/benchmarks/dev/paired_dev_64_v1_2_ai_reviewed.jsonl",
            "annotations_sha256": _sha256(ANN_PATH),
            "phase5d_ablation_csv": "experiments/artifacts/phase5d_c3_c6_ablations.csv",
            "phase5d_ablation_csv_sha256": _sha256(P5D_ABL_CSV),
            "generator_model": "Qwen/Qwen2.5-1.5B-Instruct",
            "nli_model": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
            "nli_selection_status": "provisional_leading_candidate_not_finalized",
            "seed": 42,
        },
        "c3_c6_ablations": ablation_summaries,
        "c3_full_64_served_decision_summary": {
            "n_total": 64,
            "n_resolved_expected_abstain": len(el_served),
            "n_excluded_unresolved": 64 - len(el_served),
            "excluded_unresolved_ids": [r["example_id"] for r in c3_parity_rows if r["expected_abstain"] not in (0, 1)],
            "native_prompt_abstentions": c3_native_abst,
            "all_native_abstentions_preserved_as_refused": c3_native_all_refused,
            "served_tp": s_tp,
            "served_fp_complete_false_refusal": s_fp,
            "served_fn": s_fn,
            "served_tn": s_tn,
            "appropriate_abstention_agreement": round((s_tp + s_tn) / len(el_served), 4),
            "justified_refusal_hit_count": s_tp,
            "by_condition_statuses": served_by_cond,
        },
    }

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.write_text(json.dumps(c3_manifest, indent=2), encoding="utf-8")

    # Write versioned runtime YAML config (preserving historical configs/colab.yaml untouched!)
    base_colab = yaml.safe_load(HISTORICAL_COLAB_YAML.read_text(encoding="utf-8"))
    frozen_yaml = json.loads(json.dumps(base_colab))
    frozen_yaml["verification"]["nli_model"] = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    frozen_yaml["verification"]["evidence_sufficiency"]["gate_mode"] = "soft_signal"
    frozen_yaml["verification"]["evidence_sufficiency"]["use_nli_sufficiency"] = False
    frozen_yaml["verification"]["evidence_sufficiency"]["use_lightweight_normalization"] = True
    frozen_yaml["verification"]["contradiction_detection"]["aggregation"] = "min"
    frozen_yaml["uncertainty"] = {
        "weights": dict(POLICY_PARAMS["weights"]),
        "refusal_threshold": POLICY_PARAMS["calibrated_abstain_threshold"],
        "caution_threshold": POLICY_PARAMS["caution_threshold"],
        "abstain_threshold": POLICY_PARAMS["calibrated_abstain_threshold"],
        "min_evidence_score": 0.35,
        "missing_citation_penalty": POLICY_PARAMS["missing_citation_penalty"],
        "claim_risk_mode": POLICY_PARAMS["claim_risk_mode"],
        "aggregation_family": POLICY_PARAMS["aggregation_family"],
        "conflict_override_threshold": POLICY_PARAMS["conflict_override_threshold"],
        "conflict_override_floor": POLICY_PARAMS["conflict_override_floor"],
        "calibrated_temperature": ablation_summaries["C3_trustrag_full"]["fitted_temperature"],
        "calibration_source_status": "exploratory_ai_reviewed_not_confirmatory",
        "policy_mode": "uncertainty_tiered",
        "hard_conflict_abstain": False,
        "calibration_method": "temperature",
    }
    OUT_YAML.write_text(
        "# TrustRAG Phase 5E Frozen EXPLORATORY Policy Config (AI-reviewed, human_verified: false)\n"
        "# Historical configs/colab.yaml & configs/default.yaml remain untouched.\n"
        + yaml.safe_dump(frozen_yaml, sort_keys=False),
        encoding="utf-8",
    )

    parity_payload = {
        "phase": "5e_offline_to_live_parity_validation",
        "status": "PASSED",
        "max_raw_risk_diff_global": round(max_risk_diff_global, 8),
        "max_cal_conf_diff_global": round(max_cal_diff_global, 8),
        "decision_mismatches_global": decision_mismatches_global,
        "c3_64_case_rows": c3_parity_rows,
    }
    OUT_PARITY.write_text(json.dumps(parity_payload, indent=2), encoding="utf-8")

    print(f"PARITY PASSED: max_risk_diff={max_risk_diff_global:.8f}, max_cal_diff={max_cal_diff_global:.8f}, mismatches={decision_mismatches_global}")
    for cid in ABLATION_CONFIGS:
        ab = ablation_summaries[cid]
        print(
            f"  {cid:30s} | T={ab['fitted_temperature']:.4f} | "
            f"OOF B={ab['oof_nested_cv_metrics_phase5d']['oof_brier']:.4f} "
            f"F1={ab['oof_nested_cv_metrics_phase5d']['strict_refusal_f1']:.3f} "
            f"FRR={ab['oof_nested_cv_metrics_phase5d']['strict_frr']:.3f} | "
            f"FULL_DEV B={ab['full_dev_fitted_metrics_NOT_independent']['brier']:.4f} "
            f"F1={ab['full_dev_fitted_metrics_NOT_independent']['refusal_f1']:.3f} "
            f"FRR={ab['full_dev_fitted_metrics_NOT_independent']['false_refusal_rate']:.3f} "
            f"Cov={ab['full_dev_fitted_metrics_NOT_independent']['coverage']:.3f}"
        )
    print("\nC3 Full 64 served-decision summary:", json.dumps(c3_manifest["c3_full_64_served_decision_summary"], indent=2))
    print(f"\nSaved:\n  {OUT_MANIFEST}\n  {OUT_YAML}\n  {OUT_PARITY}")


if __name__ == "__main__":
    main()
