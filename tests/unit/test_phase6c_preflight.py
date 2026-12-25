"""Phase 6C regression tests: build_info, batching, restore, resume artifact, EM/F1 & worksheet."""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

import pytest

from trustrag.config import load_config
from trustrag.evaluation.controlled_runner import (
    ALL_SIX_CONFIGS,
    build_config_for_frozen_ablation,
    compute_run_fingerprint,
    get_git_state,
    load_build_info,
    load_frozen_policy_manifest,
    restore_checkpoint_files,
    run_controlled_evaluation,
    sha256_file,
    write_resume_verification_artifact,
)
from trustrag.evaluation.study_analysis import (
    exact_match,
    strip_citations_and_outer_brackets,
    token_f1,
)
from trustrag.generation.llm_client import MockLLMClient
from trustrag.verification.nli_backend import MockNLIBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "experiments/configs/phase5e_frozen_exploratory_policy.json"
FROZEN_CFG_PATH = REPO_ROOT / "configs/frozen_policy_phase5e.yaml"
DEV_V12_PATH = REPO_ROOT / "data/benchmarks/dev/paired_dev_64_v1_2.jsonl"
REF_CSV_PATH = REPO_ROOT / "data/benchmarks/test/test_v1_1_reference_review_worksheet.csv"
PHASE7_NB_PATH = REPO_ROOT / "notebooks/TrustRAG_Phase7_Final_Colab.ipynb"


def test_build_info_fallback_when_no_git_dir(tmp_path: Path) -> None:
    fake_repo = tmp_path / "TrustRAG"
    fake_repo.mkdir()
    info = {
        "schema_version": "trustrag_build_info_v1",
        "source_version": "phase6c_preflight",
        "git_commit": "abc1234",
        "git_dirty": False,
    }
    (fake_repo / "build_info.json").write_text(json.dumps(info), encoding="utf-8")
    commit, dirty = get_git_state(fake_repo)
    assert commit == "abc1234"
    assert dirty is False
    loaded = load_build_info(fake_repo)
    assert loaded is not None and loaded["source_version"] == "phase6c_preflight"


def test_build_colab_zip_embeds_build_info(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from build_colab_zip import build_colab_zip

    out_zip = tmp_path / "test_export.zip"
    zip_path, included = build_colab_zip(REPO_ROOT, out_zip)
    assert "TrustRAG/build_info.json" in included
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw = zf.read("TrustRAG/build_info.json").decode("utf-8")
        info = json.loads(raw)
    assert info["schema_version"] == "trustrag_build_info_v1"
    assert info["git_commit"] != "unknown"
    assert "experiments/configs/phase5e_frozen_exploratory_policy.json" in info["fingerprints_sha256"]
    assert "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl" in info["fingerprints_sha256"]


def test_build_colab_zip_local_git_and_portable_reexport_without_git(tmp_path: Path) -> None:
    """Test both live Git export and re-export from an extracted Colab-like directory (no .git)."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from build_colab_zip import build_colab_zip

    # 1. Local Git export records live checkout provenance
    first_zip = tmp_path / "first_export.zip"
    build_colab_zip(REPO_ROOT, first_zip)
    with zipfile.ZipFile(first_zip, "r") as zf:
        first_info = json.loads(zf.read("TrustRAG/build_info.json").decode("utf-8"))
    if (REPO_ROOT / ".git").exists():
        assert first_info["provenance_source"] == "git_checkout"
        assert first_info["repackaged_from_build_info"] is False
    assert first_info["git_commit"] != "unknown"

    # 2. Extract into isolated directory without .git and re-export
    extracted_root = tmp_path / "extracted"
    with zipfile.ZipFile(first_zip, "r") as zf:
        zf.extractall(extracted_root)
    sim_repo = extracted_root / "TrustRAG"
    assert not (sim_repo / ".git").exists()
    assert (sim_repo / "build_info.json").is_file()

    reexport_zip = tmp_path / "reexport.zip"
    _, included = build_colab_zip(sim_repo, reexport_zip)
    assert "TrustRAG/build_info.json" in included
    with zipfile.ZipFile(reexport_zip, "r") as zf:
        re_info = json.loads(zf.read("TrustRAG/build_info.json").decode("utf-8"))

    # Preserves original commit without falsely claiming a fresh clean Git checkout
    assert re_info["git_commit"] == first_info["git_commit"]
    assert re_info["git_commit_full"] == first_info["git_commit_full"]
    assert re_info["git_branch"] == first_info["git_branch"]
    assert re_info["provenance_source"] == "embedded_build_info_reexport"
    assert re_info["repackaged_from_build_info"] is True
    assert re_info["git_dirty"] is None
    assert re_info["original_git_dirty"] == first_info["git_dirty"]
    assert re_info["original_built_utc"] == first_info["built_utc"]
    assert re_info["fingerprints_match_original_build"] is True

    # 3. Modifying a fingerprinted file flips fingerprints_match_original_build to False
    cfg_file = sim_repo / "configs/default.yaml"
    cfg_file.write_text(cfg_file.read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8")
    mod_zip = tmp_path / "reexport_modified.zip"
    build_colab_zip(sim_repo, mod_zip)
    with zipfile.ZipFile(mod_zip, "r") as zf:
        mod_info = json.loads(zf.read("TrustRAG/build_info.json").decode("utf-8"))
    assert mod_info["git_commit"] == first_info["git_commit"]
    assert mod_info["provenance_source"] == "embedded_build_info_reexport"
    assert mod_info["git_dirty"] is None
    assert mod_info["fingerprints_match_original_build"] is False


def test_resumable_batch_execution_and_resume_artifact(tmp_path: Path) -> None:
    base_cfg = load_config(FROZEN_CFG_PATH, enforce_cache_env=False)
    llm = MockLLMClient(default_response="Supported answer [c1].")
    nli = MockNLIBackend()
    ckpt = tmp_path / "batched.jsonl"
    resume_out = tmp_path / "batched_resume_check.json"

    # 2 configs * 4 examples = 8 total planned, executed in caps of 3 -> 3, 3, 2
    r1 = run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag", "C3_trustrag_full"),
        max_examples=4,
        max_new_evaluations=3,
        allow_mock=True,
        pilot_forbid_test_split=True,
    )
    assert r1["executed_this_call"] == 3
    assert r1["total_completed"] == 3
    assert r1["remaining"] == 5
    assert r1["batch_limit_reached"] is True
    assert r1["complete"] is False

    r2 = run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag", "C3_trustrag_full"),
        max_examples=4,
        max_new_evaluations=3,
        allow_mock=True,
        pilot_forbid_test_split=True,
    )
    assert r2["executed_this_call"] == 3
    assert r2["skipped_existing"] == 3
    assert r2["total_completed"] == 6
    assert r2["remaining"] == 2
    assert r2["complete"] is False

    r3 = run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag", "C3_trustrag_full"),
        max_examples=4,
        max_new_evaluations=3,
        allow_mock=True,
        pilot_forbid_test_split=True,
    )
    assert r3["executed_this_call"] == 2
    assert r3["skipped_existing"] == 6
    assert r3["total_completed"] == 8
    assert r3["remaining"] == 0
    assert r3["complete"] is True

    # Resume verification pass (should skip all 8 with 0 executions)
    r_chk = run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag", "C3_trustrag_full"),
        max_examples=4,
        max_new_evaluations=1,
        allow_mock=True,
        pilot_forbid_test_split=True,
    )
    art = write_resume_verification_artifact(
        resume_out,
        run_result=r_chk,
        completed_before=8,
        checkpoint_path=ckpt,
    )
    assert resume_out.is_file()
    assert art["resume_idempotent"] is True
    assert art["executed_this_call"] == 0
    assert art["skipped_existing"] == 8
    assert art["duplicate_keys_detected"] == 0


def test_restore_checkpoint_files_validations(tmp_path: Path) -> None:
    base_cfg = load_config(FROZEN_CFG_PATH, enforce_cache_env=False)
    manifest = load_frozen_policy_manifest(MANIFEST_PATH)
    manifest_sha = sha256_file(MANIFEST_PATH)
    bench_sha = sha256_file(DEV_V12_PATH)
    llm = MockLLMClient(default_response="Supported [c1].")
    nli = MockNLIBackend()

    src_ckpt = tmp_path / "src.jsonl"
    run_controlled_evaluation(
        base_config=base_cfg,
        manifest_path=MANIFEST_PATH,
        benchmark_path=DEV_V12_PATH,
        checkpoint_path=src_ckpt,
        llm_client=llm,
        nli_backend=nli,
        configs=("C1_conventional_rag",),
        max_examples=2,
        allow_mock=True,
    )
    src_meta = src_ckpt.with_suffix(".jsonl.meta.json")
    per_t = {"C1_conventional_rag": None}
    fp = compute_run_fingerprint(
        base_config=base_cfg,
        manifest_sha256=manifest_sha,
        benchmark_sha256=bench_sha,
        configs=("C1_conventional_rag",),
        seed=base_cfg.project.seed,
        per_config_temps=per_t,
    )
    src_sha = sha256_file(src_ckpt)

    # Happy-path restore into fresh destination
    dst_ckpt = tmp_path / "fresh" / "restored.jsonl"
    res = restore_checkpoint_files(
        source_jsonl=src_ckpt,
        source_meta=src_meta,
        dest_checkpoint_path=dst_ckpt,
        expected_config_hash=fp,
        expected_manifest_sha256=manifest_sha,
        expected_benchmark_sha256=bench_sha,
        expected_jsonl_sha256=src_sha,
    )
    assert res["restored_records"] == 2
    assert dst_ckpt.is_file()
    assert dst_ckpt.with_suffix(".jsonl.meta.json").is_file()

    # SHA-256 mismatch rejected
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        restore_checkpoint_files(
            source_jsonl=src_ckpt,
            source_meta=src_meta,
            dest_checkpoint_path=dst_ckpt,
            expected_config_hash=fp,
            expected_manifest_sha256=manifest_sha,
            expected_benchmark_sha256=bench_sha,
            expected_jsonl_sha256="deadbeef",
        )

    # Config hash mismatch rejected
    with pytest.raises(ValueError, match="config_hash"):
        restore_checkpoint_files(
            source_jsonl=src_ckpt,
            source_meta=src_meta,
            dest_checkpoint_path=dst_ckpt,
            expected_config_hash="wrong_hash",
            expected_manifest_sha256=manifest_sha,
            expected_benchmark_sha256=bench_sha,
        )

    # Duplicate key rejected
    dup_ckpt = tmp_path / "dup.jsonl"
    lines = src_ckpt.read_text(encoding="utf-8").splitlines()
    dup_ckpt.write_text("\n".join([lines[0], lines[0]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate checkpoint key"):
        restore_checkpoint_files(
            source_jsonl=dup_ckpt,
            source_meta=src_meta,
            dest_checkpoint_path=dst_ckpt,
            expected_config_hash=fp,
            expected_manifest_sha256=manifest_sha,
            expected_benchmark_sha256=bench_sha,
        )

    # Trailing truncated line skipped safely
    trunc_ckpt = tmp_path / "trunc.jsonl"
    trunc_ckpt.write_text("\n".join(lines) + '\n{"key":"partial', encoding="utf-8")
    res_t = restore_checkpoint_files(
        source_jsonl=trunc_ckpt,
        source_meta=src_meta,
        dest_checkpoint_path=tmp_path / "fresh2" / "restored.jsonl",
        expected_config_hash=fp,
        expected_manifest_sha256=manifest_sha,
        expected_benchmark_sha256=bench_sha,
    )
    assert res_t["restored_records"] == 2
    assert res_t["skipped_truncated_tail"] is True

    # Ensure manifest still loaded cleanly (sanity check on original model settings)
    assert manifest["provenance"]["generator_model"] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_qa_normalization_strips_outer_brackets_and_citations() -> None:
    raw = "[ENIAC was formally dedicated in 1946.] [c3]"
    assert strip_citations_and_outer_brackets(raw) == "ENIAC was formally dedicated in 1946."
    assert exact_match("[1980] [c1]", "1980") == 1.0
    assert exact_match("[Paris] [chunk_id:c2]", "Paris") == 1.0
    assert exact_match("pressure [cb]", "pressure") == 1.0
    assert token_f1("[Golden Gate Bridge] [p3]", "Golden Gate Bridge") == pytest.approx(1.0)
    # Unbalanced brackets must not be corrupted
    assert strip_citations_and_outer_brackets("[note about x") == "[note about x"


def test_frozen_model_settings_and_ablation_temps_enforced() -> None:
    base_cfg = load_config(FROZEN_CFG_PATH, enforce_cache_env=False)
    manifest = load_frozen_policy_manifest(MANIFEST_PATH)
    assert base_cfg.generation.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert base_cfg.generation.dtype == "float16"
    assert base_cfg.generation.temperature == 0.0
    assert base_cfg.generation.max_tokens == 256
    assert base_cfg.project.seed == 42
    for cid in ALL_SIX_CONFIGS:
        rc = build_config_for_frozen_ablation(base_cfg, manifest, cid)
        assert rc.generation.model == "Qwen/Qwen2.5-1.5B-Instruct"
        assert rc.generation.temperature == 0.0
        assert rc.project.seed == 42
        assert rc.adaptive_retrieval.enabled is False


def test_reference_review_worksheet_and_phase7_safety_gate() -> None:
    with REF_CSV_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 50
    assert len({r["base_question_id"] for r in rows}) == 50
    n_search = sum(1 for r in rows if r["verification_flag"].startswith("search_verified"))
    n_pending = sum(1 for r in rows if r["verification_flag"].startswith("pending_live_url"))
    assert n_search == 8 and n_pending == 42
    # Blank human-review columns — never pre-filled as approved!
    assert all(r["reviewer_decision"] == "" for r in rows)
    assert all(r["reviewer_fact_verified"] == "" for r in rows)
    # Items without search verification must NOT have fabricated URLs
    assert all(
        r["authoritative_url_if_checked"] == ""
        for r in rows
        if r["verification_flag"].startswith("pending_live_url")
    )

    nb_raw = PHASE7_NB_PATH.read_text(encoding="utf-8")
    assert "USER_APPROVED_FINAL_TEST_RUN = False" in nb_raw
    assert "BATCH_SIZE = 200" in nb_raw
    assert "DOWNLOAD_BETWEEN_BATCHES_IF_EPHEMERAL = True" in nb_raw
    assert "restore_checkpoint_files" in nb_raw
    assert "write_resume_verification_artifact" in nb_raw
    assert "build_info.json" in nb_raw
