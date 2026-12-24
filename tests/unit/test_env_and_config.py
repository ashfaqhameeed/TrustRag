"""Unit tests for D-drive cache enforcement, config loading, and 6-config presets."""

from __future__ import annotations

from pathlib import Path

import pytest

from trustrag.config import apply_config_preset, load_config
from trustrag.utils.env import (
    assert_caches_under_root,
    bootstrap_cache_env,
    get_resolved_cache_env,
)


def test_bootstrap_cache_env_sets_and_verifies_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("HF_HOME", "OLLAMA_MODELS", "PIP_CACHE_DIR", "TMP", "TEMP"):
        monkeypatch.delenv(var, raising=False)

    cache_root = tmp_path / "cache"
    resolved = bootstrap_cache_env(
        cache_overrides={
            "HF_HOME": cache_root / "huggingface",
            "OLLAMA_MODELS": cache_root / "ollama_models",
            "PIP_CACHE_DIR": cache_root / "pip",
            "TMP": cache_root / "tmp",
            "TEMP": cache_root / "tmp",
        },
        override_existing=True,
        create_dirs=True,
    )
    assert set(resolved) == {"HF_HOME", "OLLAMA_MODELS", "PIP_CACHE_DIR", "TMP", "TEMP"}
    for val in resolved.values():
        assert Path(val).is_dir()

    assert_caches_under_root(cache_root)
    assert get_resolved_cache_env()["HF_HOME"] == resolved["HF_HOME"]


def test_assert_caches_under_root_fails_outside_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "outside" / "hf"))
    with pytest.raises(RuntimeError, match="Cache directory enforcement failed"):
        assert_caches_under_root(tmp_path / "allowed")


def test_load_default_yaml_preserves_phase2a_hardware_and_methodology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRUSTRAG_DEVICE", raising=False)
    monkeypatch.delenv("TRUSTRAG_EXECUTION_BACKEND", raising=False)
    monkeypatch.delenv("TRUSTRAG_LLM_BACKEND", raising=False)
    monkeypatch.delenv("TRUSTRAG_LLM_MODEL", raising=False)
    monkeypatch.delenv("TRUSTRAG_LLM_DTYPE", raising=False)
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    assert cfg.runtime.device == "cpu"
    assert cfg.runtime.sequential_model_loading is True
    assert cfg.adaptive_retrieval.enabled is False
    assert cfg.project.allow_mock_in_experiments is False
    assert cfg.retrieval.embedding_model == "BAAI/bge-small-en-v1.5"
    assert cfg.retrieval.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert cfg.verification.nli_model == "cross-encoder/nli-deberta-v3-small"
    assert cfg.generation.model == "qwen2.5:1.5b"
    assert cfg.experiment.num_base_test_questions == 50
    assert cfg.experiment.total_planned_test_evaluations == 1200
    assert len(cfg.experiment.configs) == 6
    assert cfg.config_hash() == load_config("configs/default.yaml", enforce_cache_env=False).config_hash()


def test_six_config_presets_toggle_expected_modules() -> None:
    base = load_config("configs/default.yaml", enforce_cache_env=False)

    c1 = apply_config_preset(base, "C1_conventional_rag")
    assert not c1.generation.abstention_prompt_enabled
    assert not c1.verification.evidence_sufficiency.enabled
    assert not c1.verification.claim_verification.enabled
    assert not c1.verification.contradiction_detection.enabled
    assert not c1.adaptive_retrieval.enabled

    c2 = apply_config_preset(base, "C2_prompt_abstention_rag")
    assert c2.generation.abstention_prompt_enabled
    assert not c2.verification.evidence_sufficiency.enabled
    assert not c2.verification.claim_verification.enabled
    assert not c2.verification.contradiction_detection.enabled

    c3 = apply_config_preset(base, "C3_trustrag_full")
    assert c3.verification.evidence_sufficiency.enabled
    assert c3.verification.claim_verification.enabled
    assert c3.verification.contradiction_detection.enabled
    assert not c3.adaptive_retrieval.enabled

    c4 = apply_config_preset(base, "C4_no_evidence_sufficiency")
    assert not c4.verification.evidence_sufficiency.enabled
    assert c4.verification.claim_verification.enabled
    assert c4.verification.contradiction_detection.enabled

    c5 = apply_config_preset(base, "C5_no_claim_verification")
    assert c5.verification.evidence_sufficiency.enabled
    assert not c5.verification.claim_verification.enabled
    assert c5.verification.contradiction_detection.enabled

    c6 = apply_config_preset(base, "C6_no_contradiction_detection")
    assert c6.verification.evidence_sufficiency.enabled
    assert c6.verification.claim_verification.enabled
    assert not c6.verification.contradiction_detection.enabled
