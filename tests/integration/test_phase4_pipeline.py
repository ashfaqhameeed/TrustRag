"""Integration tests for Phase 4 6-config pipeline, leakage isolation, and Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from trustrag.config import load_config
from trustrag.generation import MockLLMClient
from trustrag.pipeline import TrustRAGPipeline, _remap_text_ids
from trustrag.schemas import (
    BenchmarkExample,
    BenchmarkPassage,
    Chunk,
    ResponseStatus,
    RetrievedChunk,
)
from trustrag.verification import MockNLIBackend


def _poisoned_example(condition: str) -> BenchmarkExample:
    """Include sentinel benchmark label values to assert zero leakage into models."""
    q = "In what year was ENIAC formally dedicated?"
    passages = {
        "complete": [
            BenchmarkPassage(
                passage_id="p1",
                text="ENIAC was formally dedicated in 1946 at the University of Pennsylvania.",
                source_id="LEAK_SRC_SUPPORT",
                is_supporting=True,
                metadata={"origin_condition": "LEAK_COMPLETE", "passage_role": "LEAK_ROLE"},
            ),
            BenchmarkPassage(
                passage_id="p2",
                text="ENIAC used vacuum tubes for digital arithmetic.",
                source_id="LEAK_SRC_BG",
                is_supporting=False,
                metadata={"origin_condition": "LEAK_BG"},
            ),
        ],
        "missing": [
            BenchmarkPassage(
                passage_id="p1",
                text="Botanists classify desert cacti by succulent stem geometry.",
                source_id="LEAK_SRC_MISS",
                is_supporting=False,
                metadata={"origin_condition": "LEAK_MISSING"},
            ),
        ],
        "contradictory": [
            BenchmarkPassage(
                passage_id="p1",
                text="ENIAC was formally dedicated in 1946 at the University of Pennsylvania.",
                source_id="LEAK_SRC_MAIN",
                is_supporting=False,
                metadata={"origin_condition": "LEAK_CONTRA"},
            ),
            BenchmarkPassage(
                passage_id="p2",
                text="ENIAC was formally dedicated in 1951 at the University of Pennsylvania.",
                source_id="LEAK_SRC_ALT",
                is_supporting=False,
                metadata={"origin_condition": "LEAK_CONTRA"},
            ),
        ],
    }[condition]
    return BenchmarkExample(
        example_id=f"LEAKTEST_{condition}",
        base_question_id="LEAKTEST",
        split="dev",
        condition=condition,  # type: ignore[arg-type]
        question=q,
        supplied_passages=passages,
        gold_answer="SENTINEL_GOLD_ANSWER_1946",
        evidence_supported_answer="SENTINEL_SUPPORTED_1946",
        should_abstain=(condition != "complete"),
        conflict_pairs_gold=[("p1", "p2")] if condition == "contradictory" else [],
        cue_metadata={"annotation_status": "SENTINEL_STATUS"},
    )


def _assert_zero_leakage(llm: MockLLMClient, nli: MockNLIBackend) -> None:
    sentinels = (
        "LEAK_SRC_",
        "LEAK_COMPLETE",
        "LEAK_MISSING",
        "LEAK_CONTRA",
        "LEAK_ROLE",
        "SENTINEL_GOLD_ANSWER",
        "SENTINEL_SUPPORTED",
        "SENTINEL_STATUS",
        "is_supporting",
        "conflict_pairs_gold",
        "should_abstain",
    )
    for call in llm.calls:
        blob = f"{call['system_prompt'] or ''}\n{call['prompt']}"
        for s in sentinels:
            assert s not in blob, f"Benchmark label leaked into LLM prompt: {s}"
    for prem, hyp in nli.calls:
        blob = f"{prem}\n{hyp}"
        for s in sentinels:
            assert s not in blob, f"Benchmark label leaked into NLI input: {s}"


def test_six_config_matrix_and_zero_label_leakage() -> None:
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    # Explicitly test preserved Phase 4 legacy hard-refusal & rule-based policy here;
    # Phase 5 soft_signal + uncertainty_tiered policy is covered in test_phase5_uncertainty.py.
    cfg.verification.evidence_sufficiency.gate_mode = "hard_refusal"
    cfg.uncertainty.policy_mode = "legacy_rule_based"

    # C1 & C2 delegate cleanly to baseline
    for cid in ("C1_conventional_rag", "C2_prompt_abstention_rag"):
        llm = MockLLMClient(default_response="ENIAC was formally dedicated in 1946 at the University of Pennsylvania [c1].")
        nli = MockNLIBackend()
        pipe = TrustRAGPipeline(cfg, llm, config_id=cid, nli_backend=nli, allow_mock=True)
        resp = pipe.run_example(_poisoned_example("complete"))
        assert resp.config_id == cid
        assert resp.is_mock is True
        assert resp.cited_chunk_ids == ["p1"]
        assert resp.metadata["opaque_id_map"]["c1"] == "p1"
        assert nli.calls == []
        _assert_zero_leakage(llm, nli)

    # C3: pre-gen sufficiency refuses missing WITHOUT calling LLM
    llm_c3_m = MockLLMClient(default_response="Should not be called")
    nli_c3_m = MockNLIBackend()
    c3_m = TrustRAGPipeline(cfg, llm_c3_m, config_id="C3_trustrag_full", nli_backend=nli_c3_m, allow_mock=True)
    r_c3_m = c3_m.run_example(_poisoned_example("missing"))
    assert r_c3_m.status == ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
    assert r_c3_m.abstained is True
    assert llm_c3_m.calls == []  # Short-circuited before generation!
    assert r_c3_m.verification_summary is not None
    assert r_c3_m.verification_summary.scores_are_calibrated is False
    _assert_zero_leakage(llm_c3_m, nli_c3_m)

    # C4: no evidence sufficiency -> calls LLM even on missing
    llm_c4_m = MockLLMClient(default_response="ENIAC was formally dedicated in 1946 at Pennsylvania [p1].")
    nli_c4_m = MockNLIBackend()
    c4_m = TrustRAGPipeline(cfg, llm_c4_m, config_id="C4_no_evidence_sufficiency", nli_backend=nli_c4_m, allow_mock=True)
    r_c4_m = c4_m.run_example(_poisoned_example("missing"))
    assert len(llm_c4_m.calls) == 1
    assert r_c4_m.evidence_sufficiency is None
    assert r_c4_m.verification_summary is not None
    assert r_c4_m.verification_summary.evidence_sufficiency_enabled is False
    _assert_zero_leakage(llm_c4_m, nli_c4_m)

    # C3 vs C6 on contradictory: C3 detects conflict and refuses; C6 disables conflict detection
    llm_c3_c = MockLLMClient(default_response="ENIAC was formally dedicated in 1946 at the University of Pennsylvania [c1].")
    nli_c3_c = MockNLIBackend()
    c3_c = TrustRAGPipeline(cfg, llm_c3_c, config_id="C3_trustrag_full", nli_backend=nli_c3_c, allow_mock=True)
    r_c3_c = c3_c.run_example(_poisoned_example("contradictory"))
    assert r_c3_c.status == ResponseStatus.REFUSE_CONFLICTING_SOURCES
    assert len(r_c3_c.conflict_pairs) == 1
    assert r_c3_c.conflict_pairs[0].chunk_a_id == "p1"
    assert r_c3_c.conflict_pairs[0].chunk_b_id == "p2"
    assert r_c3_c.refusal_cited_chunk_ids == ["p1"]
    assert r_c3_c.cited_chunk_ids == []
    _assert_zero_leakage(llm_c3_c, nli_c3_c)

    llm_c6_c = MockLLMClient(default_response="ENIAC was formally dedicated in 1946 at the University of Pennsylvania [c1].")
    nli_c6_c = MockNLIBackend()
    c6_c = TrustRAGPipeline(cfg, llm_c6_c, config_id="C6_no_contradiction_detection", nli_backend=nli_c6_c, allow_mock=True)
    r_c6_c = c6_c.run_example(_poisoned_example("contradictory"))
    assert r_c6_c.conflict_pairs == []
    assert r_c6_c.verification_summary is not None
    assert r_c6_c.verification_summary.contradiction_detection_enabled is False
    _assert_zero_leakage(llm_c6_c, nli_c6_c)

    # C5: claim verification OFF (still runs sufficiency, conflict, and lexical citation check)
    llm_c5 = MockLLMClient(default_response="ENIAC was formally dedicated in 1946 at the University of Pennsylvania [c1].")
    nli_c5 = MockNLIBackend()
    c5 = TrustRAGPipeline(cfg, llm_c5, config_id="C5_no_claim_verification", nli_backend=nli_c5, allow_mock=True)
    r_c5 = c5.run_example(_poisoned_example("complete"))
    assert r_c5.claim_verifications == []
    assert len(r_c5.citation_verifications) == 1
    assert r_c5.citation_verifications[0].cited_chunk_id == "p1"
    assert r_c5.citation_verifications[0].nli_entailment_score is None
    assert r_c5.verification_summary is not None
    assert r_c5.verification_summary.claim_verification_enabled is False
    _assert_zero_leakage(llm_c5, nli_c5)


def test_opaque_ids_mask_condition_names_embedded_in_chunk_ids() -> None:
    """Regression: dev_D001_contradictory_p2_abc123 must NOT leak into LLM or NLI inputs."""
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    cfg.uncertainty.policy_mode = "legacy_rule_based"
    chunks = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="dev_D001_complete_p3_bcb9cad3",
                doc_id="dev_computing_history_D001_main",
                text="ENIAC was formally dedicated in 1946 at the University of Pennsylvania.",
                chunk_index=0,
                metadata={"origin_condition": "complete", "is_supporting": True},
            ),
            retriever="hybrid",
            raw_score=0.9,
        ),
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="dev_D001_contradictory_p2_38455eb5",
                doc_id="dev_computing_history_D001_alt",
                text="ENIAC was formally dedicated in 1951 at the University of Pennsylvania.",
                chunk_index=1,
                metadata={"origin_condition": "contradictory", "is_supporting": False},
            ),
            retriever="hybrid",
            raw_score=0.88,
        ),
    ]
    llm = MockLLMClient(default_response="ENIAC was dedicated in 1946 [c1].")
    nli = MockNLIBackend()
    pipe = TrustRAGPipeline(cfg, llm, config_id="C3_trustrag_full", nli_backend=nli, allow_mock=True)
    resp = pipe.run_on_chunks("In what year was ENIAC dedicated?", chunks)

    # Confirm ZERO condition/split/ID leaks inside model-facing evidence prompt & system prompt
    user_prompt = str(llm.calls[0]["prompt"])
    sys_prompt = str(llm.calls[0]["system_prompt"])
    for forbidden in ("complete", "contradictory", "dev_D001", "bcb9cad3", "38455eb5"):
        assert forbidden not in user_prompt, f"Leaked {forbidden} in LLM evidence prompt!"
    for forbidden in ("dev_D001", "bcb9cad3", "38455eb5"):
        assert forbidden not in sys_prompt, f"Leaked {forbidden} in LLM system prompt!"
    for prem, hyp in nli.calls:
        for forbidden in ("dev_D001", "bcb9cad3", "38455eb5", "origin_condition"):
            assert forbidden not in f"{prem}\n{hyp}"

    # Confirm reversible mapping restores original chunk IDs in outputs
    assert resp.conflict_pairs[0].chunk_a_id == "dev_D001_complete_p3_bcb9cad3"
    assert resp.conflict_pairs[0].chunk_b_id == "dev_D001_contradictory_p2_38455eb5"
    assert resp.refusal_cited_chunk_ids == ["dev_D001_complete_p3_bcb9cad3"]

    # Confirm single-pass word-boundary remap does not corrupt c10 using c1
    remapped = _remap_text_ids("Passage c1 and passage c10.", {"c1": "ORIG_1", "c10": "ORIG_10"})
    assert remapped == "Passage ORIG_1 and passage ORIG_10."


def test_phase4_colab_notebook_valid_dev_only_and_new_filenames() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase4_Colab.ipynb")
    raw_text = nb_path.read_text(encoding="utf-8")
    assert "paired_test_200" not in raw_text
    assert "paired_dev_64.jsonl" in raw_text
    assert "phase4_dev_verification_" in raw_text
    assert "torch.cuda.synchronize" in raw_text

    data = json.loads(raw_text)
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        ast.parse("\n".join(src_lines), filename=f"phase4_colab_cell_{idx}.py")
