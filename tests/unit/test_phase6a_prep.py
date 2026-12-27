"""Phase 6A regression tests: hardened test benchmark, frozen runner, CIs, matched coverage & hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from trustrag.config import load_config
from trustrag.evaluation.benchmark_validator import (
    load_benchmark_jsonl,
    validate_paired_benchmarks,
)
from trustrag.evaluation.controlled_runner import (
    ALL_SIX_CONFIGS,
    build_config_for_frozen_ablation,
    load_frozen_policy_manifest,
    run_controlled_evaluation,
)
from trustrag.evaluation.study_analysis import (
    assert_no_mock_records,
    compare_at_matched_coverage,
    compute_auroc,
    exact_match,
    paired_group_bootstrap_ci,
    paired_group_diff_bootstrap_ci,
    summarize_config_records,
    token_f1,
)
from trustrag.generation.llm_client import MockLLMClient
from trustrag.utils.integrity import load_integrity_manifest, verify_protected_artifact
from trustrag.verification.nli_backend import MockNLIBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "experiments/configs/phase5e_frozen_exploratory_policy.json"
FROZEN_CFG_PATH = REPO_ROOT / "configs/frozen_policy_phase5e.yaml"
ORIG_TEST_PATH = REPO_ROOT / "data/benchmarks/test/paired_test_200.jsonl"
HARDENED_TEST_PATH = REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl"
DEV_V12_PATH = REPO_ROOT / "data/benchmarks/dev/paired_dev_64_v1_2.jsonl"

PROTECTED_HASHES: dict[str, str] = {
    "experiments/artifacts/phase2c_c1_c2_smoke.jsonl": "1f0e9f30bfe5a2833253f77b43f3fd89d2e15164cbb7b5cc8bf6f0a91634d5c2",
    "experiments/artifacts/phase3_dev_retrieval_raw.json": "efbeba56d4fbdfcc26b923c17265281929b6f16c2d09e8ff52a9d0daace48c73",
    "experiments/artifacts/phase3_dev_retrieval_summary.json": "83675902c69381d6c409f4fdd3c15d5fcf244f9d44a34398c066910b3018e39d",
    "experiments/artifacts/phase3d_dev_retrieval_summary.json": "d6f9545b874e210e69ee1bbada219a039810b1e1c42f493afdd2c9642473c857",
    "experiments/artifacts/phase3d_dev_retrieval_raw.json": "19ef9b25e0b2b2a9fddffaee9de764971f02c1af9cdde13a34c631e2a16a4ec5",
    "experiments/artifacts/phase3d_dev_retrieval_provenance.jsonl": "ec7c218bebb39a1070a1b6ca9d2cbdd9517d9e467d70bb9d1e0b99da40db0d0f",
    "experiments/artifacts/phase4_dev_verification_summary.json": "73f68c90816a3d4798124972fbb8ffc02bb4146758ff3b755d70c6ed39762f47",
    "experiments/artifacts/phase4_dev_verification_nli_64.jsonl": "7f7fef38f15741f4a1bb7a385230ae556d87422b5c2ccc30d5ef580528c60ffe",
    "experiments/artifacts/phase4_dev_verification_c3_c6.jsonl": "35de0a344820d9f161b77e2b12736874f9455b0d9a37bbf548fb6f815bc09ab9",
    "experiments/artifacts/phase4b_nli_comparison_summary.json": "e0d5159c35349ff613db43784b531a5cdc2bc6b3e8b60530dfef179d9c7f6c71",
    "experiments/artifacts/phase4b_nli_comparison_pairs.jsonl": "268dcf4b0f041002d7acb621ecfe5ee846fd2cdabc26c657991a5fe3ed7e3009",
    "experiments/artifacts/phase4b_sanity_checks.json": "eaa1dfaad9632fffe98210f34ac59f526b745da21643840b68657760762a9f50",
    "experiments/artifacts/phase4c_dev_v1_1_summary.json": "d5eebf5995c32963a1ccc2f523b4bd0a20e0dfd31e40be49774141155f915abc",
    "experiments/artifacts/phase4c_dev_v1_1_sufficiency_64.jsonl": "f0dd087eb03dfb17494613d548ae8fd70433d464d0f84c0fbdef339a8e0a74c0",
    "experiments/artifacts/phase4c_dev_v1_1_c1_c6.jsonl": "ce58c9c9e60362cb3155ff2a09f533b9af8dbd5c64c80237216e669d16050337",
    "experiments/artifacts/phase5_dev_v1_1_summary.json": "3b6ab609b1fdc32572abdcf6e1682d3cef44fedd0e8f6ed850383ccd85c11405",
    "experiments/artifacts/phase5_dev_v1_1_c1_c2.jsonl": "c29ea344d6c8416d945209af2ad8493a9c46bee7d4c20d20ea403fd51d374b2b",
    "experiments/artifacts/phase5_dev_v1_1_features.jsonl": "f50a023276a8e681f888686358d4d076fafd263e1797a62e82c3bdb75ed06108",
    "experiments/artifacts/phase5b_dev_v1_2_summary.json": "adae808358d405d4f4ecfcbc0e6bc508dbe33d4ba1f5c70073b72533fe7cf82e",
    "experiments/artifacts/phase5b_dev_v1_2_c1_c2.jsonl": "4d1532ba0191f3b03b09433b9789612a9e0bd56d699625839f604937baa1eff1",
    "experiments/artifacts/phase5b_dev_v1_2_features.jsonl": "e51bbfe027015972a879d6d0f8c8dfe660231a2869d9796889252191ad2c7536",
    "experiments/artifacts/phase5c_exploratory_calibration_results.json": "bf47b2569901761dab061c893af298a8f74d006e52165a20d51c37435071115a",
    "experiments/artifacts/phase5d_c3_27_combinations.csv": "89b46084dd27487aa708a6ec81f021d70678e3f5b56b79106ec9ad23ee050943",
    "experiments/artifacts/phase5d_c3_c6_ablations.csv": "951f21f61d07043ad6833dc9584eb7d063afa58504883946ed7406411db30cd4",
    "experiments/artifacts/phase5d_fold_variability.csv": "d9e2c1639c4100bab86b9b182351214a4a501e6413257bd01217eb6c0189960b",
    "experiments/artifacts/phase5d_calibration_report.md": "34e030a4044ecf7860a0d21e511209cc8cdb9fa70a84e67f941699c681f47840",
    "experiments/configs/phase5e_frozen_exploratory_policy.json": "a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0",
    "configs/frozen_policy_phase5e.yaml": "fc2a57a981ef0b8239dddaae873493542ff70e8af9ce48ed6bae44feec42b9a9",
    "experiments/artifacts/phase5e_parity_validation.json": "cab74d1ea6be836b412f2153f331b779da36a706c3257193d961d3754e0f1425",
    "experiments/artifacts/phase5e_policy_freeze_report.md": "2bacfd7a485cfc83edccb7f9bba30d945ed23d558f8630a6eb2406c423d1c1ed",
    "data/benchmarks/test/paired_test_200.jsonl": "015d14decd2d0f69a5fd73ebe88ac877af523621da19d8271474da5572520057",
    "data/benchmarks/dev/paired_dev_64.jsonl": "f671a9a1efb5dae061a1f5942c954afa9aaf61cb7554bec0c71c0910b684e61d",
    "data/benchmarks/dev/paired_dev_64_v1_1.jsonl": "0c816a2c1d55a48702846deeb6f24b3402b18fe184de3cfba73b3e6f7ef7c67f",
    "data/benchmarks/dev/paired_dev_64_v1_2.jsonl": "dfe0b0f2c06fe8ffb9cb8ce31eeb20e657f0373c7c5b8f6e1697f34c2e294c9f",
    "data/benchmarks/dev/paired_dev_64_v1_2_ai_reviewed.jsonl": "a876dfd6ccb25011c01e510f2f53567e0801783f5ab2f8c6b8d70884e2ee7f0b",
    "experiments/artifacts/phase6_pilot_dev_48.jsonl": "da8f1946429d045ab72090588e96f00f4238c6e10b264224e2c9812bd8784d2f",
    "experiments/artifacts/phase6_pilot_dev_48.jsonl.meta.json": "5790d9a1d4dc872cac1a3f62d21a35222f5b363800d6c2ecb97ef6c78f26d71d",
    "experiments/artifacts/phase6_pilot_dev_summary.json": "4cc2e67351131a99637b31a4d6bcefed37981984991c7fe17959dcbf2fb58d2f",
    "experiments/artifacts/phase7_controlled_1200.jsonl": "c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499",
    "experiments/artifacts/phase7_controlled_1200.jsonl.meta.json": "5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60",
    "experiments/artifacts/phase7_controlled_1200_resume_check.json": "18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f",
    "experiments/artifacts/phase9a_end_to_end_demo_16.jsonl": "e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020",
    "experiments/artifacts/phase9a_end_to_end_demo_16_summary.json": "856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d",
    "experiments/artifacts/phase9a_custom_query_result.json": "43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


INTEGRITY_MANIFEST_PATH = (
    REPO_ROOT / "experiments/manifests/protected_artifacts_integrity_manifest.json"
)


def test_all_44_protected_artifact_and_benchmark_hashes_unchanged() -> None:
    """Verify all 44 protected artifacts preserve historical provenance & canonical LF integrity."""
    assert len(PROTECTED_HASHES) == 44
    manifest = load_integrity_manifest(INTEGRITY_MANIFEST_PATH)
    assert len(manifest) == 44
    assert set(manifest.keys()) == set(PROTECTED_HASHES.keys())

    for rel, expected_hist in PROTECTED_HASHES.items():
        entry = manifest[rel]
        assert entry["historical_original_sha256"] == expected_hist, (
            f"Historical provenance hash altered for: {rel}"
        )
        res = verify_protected_artifact(
            REPO_ROOT / rel,
            rel_path=rel,
            expected_historical_sha256=expected_hist,
            expected_canonical_lf_sha256=entry["canonical_lf_sha256"],
        )
        assert res.ok, (
            f"Integrity check failed for {rel}: status={res.status}, "
            f"actual_lf={res.actual_canonical_lf_sha256}, "
            f"expected_lf={res.expected_canonical_lf_sha256}"
        )


def test_hardened_test_benchmark_integrity_and_zero_leakage() -> None:
    hardened = load_benchmark_jsonl(HARDENED_TEST_PATH)
    dev_v12 = load_benchmark_jsonl(DEV_V12_PATH)
    assert len(hardened) == 200
    assert len({ex.base_question_id for ex in hardened}) == 50
    assert all(
        ex.cue_metadata.get("annotation_status") == "ai_reviewed_pending_human_approval"
        and ex.cue_metadata.get("human_verified") is False
        for ex in hardened
    )
    report = validate_paired_benchmarks(hardened, dev_v12)
    assert report["valid"] is True, report["errors"]
    assert report["warnings"] == []
    assert report["cross_split_leakage"]["shared_base_question_ids"] == []
    assert report["cross_split_leakage"]["shared_source_ids"] == []
    assert report["cross_split_leakage"]["shared_passage_texts_count"] == 0
    assert report["cross_split_leakage"]["near_duplicate_questions"] == []
    ov = report["test"]["mean_question_token_overlap_by_condition"]
    assert (max(ov.values()) - min(ov.values())) <= 0.10
    assert report["test"]["mean_word_ratio_max_min"] <= 1.15
    assert report["test"]["annotation_status_counts"]["manually_reviewed"] == 0

    # Zero gold/synonym leaks recorded by generator script audit
    val_json = json.loads(
        (REPO_ROOT / "data/benchmarks/test/test_v1_1_validation.json").read_text(encoding="utf-8")
    )
    assert val_json["gold_synonym_leaks_partial_missing"] == []


def test_frozen_policy_per_ablation_temperature_parity() -> None:
    base_cfg = load_config(FROZEN_CFG_PATH, enforce_cache_env=False)
    manifest = load_frozen_policy_manifest(MANIFEST_PATH)

    expected_temps = {
        "C3_trustrag_full": 0.371535,
        "C4_no_evidence_sufficiency": 0.630957,
        "C5_no_claim_verification": 0.630957,
        "C6_no_contradiction_detection": 3.162278,
    }
    for cid in ALL_SIX_CONFIGS:
        rc = build_config_for_frozen_ablation(base_cfg, manifest, cid)
        assert rc.adaptive_retrieval.enabled is False
        assert rc.experiment.benchmark_mode == "fixed_context"
        if cid in expected_temps:
            assert rc.uncertainty.calibrated_temperature == pytest.approx(expected_temps[cid], rel=1e-6)
            assert rc.uncertainty.aggregation_family == "conflict_override"
            assert rc.verification.contradiction_detection.aggregation == "min"
            assert rc.uncertainty.abstain_threshold == pytest.approx(0.30)
            assert sum(rc.uncertainty.weights.values()) == pytest.approx(1.0)
        else:
            assert rc.project.mode == "baseline"


def test_controlled_runner_checkpoint_resume_and_guards(tmp_path: Path) -> None:
    base_cfg = load_config(FROZEN_CFG_PATH, enforce_cache_env=False)
    llm = MockLLMClient(default_response="The answer is supported [c1].")
    nli = MockNLIBackend()
    ckpt = tmp_path / "pilot_resume.jsonl"

    # Mock guard blocks runs without explicit allow_mock=True
    with pytest.raises(ValueError, match="mock LLM"):
        run_controlled_evaluation(
            base_config=base_cfg,
            manifest_path=MANIFEST_PATH,
            benchmark_path=DEV_V12_PATH,
            checkpoint_path=ckpt,
            llm_client=llm,
            nli_backend=nli,
            configs=("C3_trustrag_full",),
            max_examples=2,
            allow_mock=False,
        )

    # Pilot guard blocks held-out test split
    with pytest.raises(ValueError, match="Pilot guard"):
        run_controlled_evaluation(
            base_config=base_cfg,
            manifest_path=MANIFEST_PATH,
            benchmark_path=HARDENED_TEST_PATH,
            checkpoint_path=ckpt,
            llm_client=llm,
            nli_backend=nli,
            configs=("C1_conventional_rag",),
            max_examples=2,
            allow_mock=True,
            pilot_forbid_test_split=True,
        )

    # Pass 1 executes 4 cases * 2 configs = 8 runs
    res1 = run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag", "C3_trustrag_full"),
        max_examples=4,
        allow_mock=True,
        pilot_forbid_test_split=True,
    )
    assert res1["executed_this_call"] == 8
    assert res1["total_completed"] == 8
    assert res1["is_mock"] is True
    assert res1["complete"] is True

    # Simulate interrupted trailing truncated line & verify resume skips all 8
    with ckpt.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "partial_corrupt')

    res2 = run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag", "C3_trustrag_full"),
        max_examples=4,
        allow_mock=True,
        pilot_forbid_test_split=True,
    )
    assert res2["executed_this_call"] == 0
    assert res2["skipped_existing"] == 8
    assert res2["total_completed"] == 8

    # Config/benchmark hash mismatch must fail fast
    with pytest.raises(ValueError, match="config_hash mismatch"):
        run_controlled_evaluation(
            base_config=base_cfg,
            manifest_path=MANIFEST_PATH,
            benchmark_path=HARDENED_TEST_PATH,
            checkpoint_path=ckpt,
            llm_client=llm,
            nli_backend=nli,
            configs=("C1_conventional_rag", "C3_trustrag_full"),
            max_examples=4,
            allow_mock=True,
        )


def test_study_analysis_bootstrap_matched_coverage_and_mock_guard() -> None:
    assert exact_match("The 1980!", "1980") == 1.0
    assert token_f1("Paris France", "Paris") == pytest.approx(2.0 / 3.0)
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    mock_rec = [
        {"config_id": "C3_trustrag_full", "example_id": "Q1_complete", "is_mock": True}
    ]
    with pytest.raises(ValueError, match="mock record"):
        assert_no_mock_records(mock_rec)
    with pytest.raises(ValueError, match="mock record"):
        summarize_config_records(mock_rec)

    recs_a = [
        {
            "config_id": "A",
            "example_id": f"Q{i}_c",
            "base_question_id": f"Q{i}",
            "condition": "complete",
            "should_abstain_gold": False,
            "abstained": False,
            "status": "ANSWER",
            "evidence_supported_correct": 1 if i % 2 == 0 else 0,
            "uncertainty": {"calibrated_confidence": 0.9 if i % 2 == 0 else 0.2},
            "is_mock": False,
        }
        for i in range(8)
    ]
    recs_b = [
        {
            **r,
            "config_id": "B",
            "uncertainty": {"calibrated_confidence": 0.5},
        }
        for r in recs_a
    ]
    ci_a = paired_group_bootstrap_ci(
        recs_a,
        lambda rs: sum(x["evidence_supported_correct"] for x in rs) / len(rs),
        n_resamples=300,
        seed=42,
    )
    assert 0.0 <= ci_a["ci_low"] <= ci_a["point_estimate"] <= ci_a["ci_high"] <= 1.0

    diff_ci = paired_group_diff_bootstrap_ci(
        recs_a,
        recs_b,
        lambda rs: sum(x["evidence_supported_correct"] for x in rs) / len(rs),
        n_resamples=300,
        seed=42,
    )
    assert diff_ci["point_diff"] == pytest.approx(0.0)

    mc = compare_at_matched_coverage({"A": recs_a, "B": recs_b}, coverage_targets=(0.5, 1.0))
    assert mc["A"]["points"]["0.50"]["selective_accuracy"] == pytest.approx(1.0)
    assert mc["A"]["points"]["0.50"]["selective_risk"] == pytest.approx(0.0)
    assert mc["A"]["points"]["1.00"]["selective_accuracy"] == pytest.approx(0.5)


def test_phase6_pilot_and_phase7_final_notebook_safety_guards() -> None:
    pilot_raw = (REPO_ROOT / "notebooks/TrustRAG_Phase6_Pilot_Colab.ipynb").read_text(encoding="utf-8")
    assert "paired_test_200" not in pilot_raw
    assert "pilot_forbid_test_split=True" in pilot_raw
    assert "paired_dev_64_v1_2.jsonl" in pilot_raw

    final_raw = (REPO_ROOT / "notebooks/TrustRAG_Phase7_Final_Colab.ipynb").read_text(encoding="utf-8")
    assert "USER_APPROVED_FINAL_TEST_RUN = False" in final_raw
    assert "paired_test_200_v1_1_hardened.jsonl" in final_raw
    assert "phase5e_frozen_exploratory_policy.json" in final_raw
