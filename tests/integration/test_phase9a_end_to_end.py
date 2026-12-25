"""Phase 9A tests: EndToEndTrustRAG integration, error handling & independent demo isolation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from trustrag.end_to_end import (
    EndToEndConfig,
    EndToEndDocument,
    EndToEndTrustRAG,
    detect_live_inference_status,
    prepare_unique_chunks,
)
from trustrag.generation.llm_client import MockLLMClient
from trustrag.retrieval.reranker import CrossEncoderReranker
from trustrag.verification.nli_backend import NLIScore

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeEmbedder:
    model_name = "fake-hash-embedder"
    is_mock = True

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = []
        for txt in texts:
            v = np.zeros(16, dtype=np.float32)
            for tok in re.findall(r"[a-z0-9]+", txt.lower()):
                v[hash(tok) % 16] += 1.0
            norm = float(np.linalg.norm(v))
            vecs.append(v / norm if norm > 0 else v)
        return np.vstack(vecs) if vecs else np.empty((0, 16), dtype=np.float32)

    def unload(self) -> None:
        return None


class _FakeRerankerBackend:
    model_name = "fake-reranker"

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [float(len(set(q.lower().split()) & set(d.lower().split()))) for q, d in pairs]

    def unload(self) -> None:
        return None


class _FakeNLIBackend:
    model_name = "fake-nli"
    is_mock = True

    def __init__(self, *, conflict_score: float = 0.02, entail_score: float = 0.94) -> None:
        self.conflict_score = conflict_score
        self.entail_score = entail_score

    def load(self) -> None:
        return None

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        out: list[NLIScore] = []
        for prem, hyp in pairs:
            # Trigger conflict when two texts mention different temperatures or speeds
            is_pair_conflict = ("minus 18" in prem and "minus 24" in hyp) or (
                "minus 24" in prem and "minus 18" in hyp
            )
            if is_pair_conflict:
                c = self.conflict_score
                out.append(NLIScore(entailment=0.01, neutral=max(0.0, 1.0 - c - 0.01), contradiction=c, predicted_label="contradiction"))
            else:
                e = self.entail_score
                out.append(NLIScore(entailment=e, neutral=max(0.0, 1.0 - e - 0.01), contradiction=0.01, predicted_label="entailment"))
        return out

    def unload(self) -> None:
        return None


def test_prepare_unique_chunks_deduplicates_doc_ids_and_rejects_empty() -> None:
    with pytest.raises(ValueError, match="At least one"):
        prepare_unique_chunks([])
    with pytest.raises(ValueError, match="empty text"):
        prepare_unique_chunks([EndToEndDocument(doc_id="d1", text="   ")])

    chunks = prepare_unique_chunks(
        [
            EndToEndDocument(doc_id="Same Title", text="First document about harbor rover power."),
            EndToEndDocument(doc_id="Same Title", text="Second document with duplicate title."),
        ]
    )
    assert len(chunks) == 2
    assert len({c.chunk_id for c in chunks}) == 2
    assert chunks[0].doc_id != chunks[1].doc_id


def test_end_to_end_error_guards_and_mock_blocking() -> None:
    with pytest.raises(ValueError, match="EmbeddingBackend is required"):
        EndToEndTrustRAG(
            EndToEndConfig(retrieval_method="hybrid_rrf", allow_mock=True),
            llm_client=MockLLMClient("ok [c1]"),
            nli_backend=_FakeNLIBackend(),
        )
    with pytest.raises(ValueError, match="CrossEncoderReranker is required"):
        EndToEndTrustRAG(
            EndToEndConfig(retrieval_method="bm25", use_reranker=True, allow_mock=True),
            llm_client=MockLLMClient("ok [c1]"),
            nli_backend=_FakeNLIBackend(),
        )
    # Without allow_mock=True, mock clients must be rejected!
    with pytest.raises(RuntimeError, match="mock"):
        EndToEndTrustRAG(
            EndToEndConfig(retrieval_method="bm25", allow_mock=False),
            llm_client=MockLLMClient("ok [c1]"),
            nli_backend=_FakeNLIBackend(),
        )

    engine = EndToEndTrustRAG(
        EndToEndConfig(retrieval_method="bm25", allow_mock=True),
        llm_client=MockLLMClient("ok [c1]"),
        nli_backend=_FakeNLIBackend(),
    )
    with pytest.raises(RuntimeError, match="No documents indexed"):
        engine.answer("Any question?")


@pytest.mark.parametrize(
    ("method", "use_rerank"),
    [("bm25", False), ("dense", False), ("hybrid_rrf", False), ("hybrid_rrf", True)],
)
def test_end_to_end_all_retrieval_modes_and_frozen_phase5e_policy(
    method: str,
    use_rerank: bool,
) -> None:
    docs = [
        EndToEndDocument(doc_id="rover", title="Rover Spec", text="The harbor rover battery pack is rated at 48 volts nominal."),
        EndToEndDocument(doc_id="ferry", title="Ferry Note", text="The ferry docks at Pier 4 every morning."),
        EndToEndDocument(doc_id="fern", title="Fern SOP", text="The fern conservatory keeps relative humidity at 68 percent."),
    ]
    embedder = _FakeEmbedder() if method in {"dense", "hybrid_rrf"} else None
    reranker = CrossEncoderReranker(backend=_FakeRerankerBackend(), enabled=True) if use_rerank else None
    cfg = EndToEndConfig(retrieval_method=method, use_reranker=use_rerank, top_k_context=2, allow_mock=True)  # type: ignore[arg-type]

    engine = EndToEndTrustRAG(
        cfg,
        llm_client=MockLLMClient("The harbor rover battery pack is rated at 48 volts nominal. [c1]"),
        nli_backend=_FakeNLIBackend(entail_score=0.95),
        embedder=embedder,
        reranker=reranker,
        repo_root=REPO_ROOT,
    )
    stats = engine.index_documents(docs)
    assert stats["num_documents"] == 3
    assert stats["num_chunks"] == 3

    res = engine.answer("What is the harbor rover battery pack voltage?", example_id="TEST_E2E")
    payload = res.to_dict()

    # Exact frozen Phase 5E parameters preserved
    prov = payload["provenance"]
    assert prov["evaluation_track"] == "end_to_end_live_demo"
    assert prov["c3_temperature"] == pytest.approx(0.371535, abs=1e-6)
    assert prov["conflict_aggregation"] == "min"
    assert prov["conflict_override_threshold"] == pytest.approx(0.55)
    assert prov["calibrated_abstain_threshold"] == pytest.approx(0.30)
    assert prov["weights"] == {
        "evidence_sufficiency": 0.25,
        "claim_verification": 0.35,
        "contradiction": 0.25,
        "citation_validity": 0.15,
    }
    assert payload["is_mock"] is True
    assert payload["generated_candidate_text"]
    assert payload["served_answer"]
    assert payload["plain_summary"]
    assert len(payload["retrieved_passages"]) == 2
    assert "end_to_end_query_ms" in payload["timings_ms"]
    assert "total_ram_gb" in payload["memory_snapshot"]


def test_end_to_end_withholds_conflicting_documents() -> None:
    docs = [
        EndToEndDocument(doc_id="vault_a", text="Seed accessions are stored at minus 18 degrees Celsius."),
        EndToEndDocument(doc_id="vault_b", text="Seed accessions are stored at minus 24 degrees Celsius."),
    ]
    engine = EndToEndTrustRAG(
        EndToEndConfig(retrieval_method="hybrid_rrf", allow_mock=True, top_k_context=2),
        llm_client=MockLLMClient("Seed accessions are stored at minus 18 degrees Celsius. [c1]"),
        nli_backend=_FakeNLIBackend(conflict_score=0.92, entail_score=0.94),
        embedder=_FakeEmbedder(),
        repo_root=REPO_ROOT,
    )
    engine.index_documents(docs)
    res = engine.answer("What temperature are seed accessions stored at?")
    assert res.response.abstained is True
    assert res.response.status.value == "REFUSE_CONFLICTING_SOURCES"
    assert "disagree" in res.plain_summary.lower()
    assert res.response.generated_candidate_text is not None
    assert "minus 18" not in res.response.served_answer.lower()


def test_independent_demo_bundle_has_zero_overlap_with_frozen_benchmarks() -> None:
    corpus = json.loads((REPO_ROOT / "data/demo/independent_demo_corpus.json").read_text(encoding="utf-8"))
    q_bundle = json.loads((REPO_ROOT / "data/demo/independent_demo_questions.json").read_text(encoding="utf-8"))

    docs = corpus["documents"]
    qs = q_bundle["questions"]
    assert len(docs) == 18
    assert len({d["doc_id"] for d in docs}) == 18
    assert 12 <= len(qs) <= 20
    assert len({q["demo_id"] for q in qs}) == len(qs)

    by_scen: dict[str, int] = {}
    for q in qs:
        by_scen[q["scenario"]] = by_scen.get(q["scenario"], 0) + 1
    assert set(by_scen.keys()) == {"supported", "incomplete", "missing", "contradictory"}
    assert all(cnt >= 3 for cnt in by_scen.values())
    assert any("challenging" in q["difficulty"] for q in qs)

    # Zero question overlap with frozen test_v1.2 and dev_v1.2 benchmarks
    frozen_qs: set[str] = set()
    for path in (
        REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl",
        REPO_ROOT / "data/benchmarks/dev/paired_dev_64_v1_2.jsonl",
    ):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                frozen_qs.add(json.loads(line)["question"].strip().lower())
    for q in qs:
        assert q["question"].strip().lower() not in frozen_qs


def test_detect_live_inference_status_is_safe_offline() -> None:
    st = detect_live_inference_status()
    assert isinstance(st["live_ready"], bool)
    assert "reason" in st
    assert "ollama_reachable" in st
