"""Integration tests for C1/C2 baselines, mock guards, and Ollama client contract."""

from __future__ import annotations

import httpx
import pytest

from trustrag.baselines import BaselineRAGPipeline
from trustrag.config import load_config
from trustrag.generation import (
    ABSTENTION_MARKER,
    MockLLMClient,
    OllamaClient,
    assert_not_mock_for_experiment,
    detect_prompt_abstention,
    extract_citations,
)
from trustrag.retrieval.dense import DenseRetriever
from trustrag.schemas import Chunk, ResponseStatus


def test_mock_client_is_blocked_without_explicit_allow_flag() -> None:
    mock = MockLLMClient()
    with pytest.raises(RuntimeError, match="strictly restricted to software testing"):
        assert_not_mock_for_experiment(mock, allow_mock=False)

    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    with pytest.raises(RuntimeError, match="strictly restricted to software testing"):
        BaselineRAGPipeline(cfg, mock, config_id="C1_conventional_rag")


def test_c1_and_c2_paired_examples_with_mock_test_client(sample_paired_examples) -> None:
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)

    c1_mock = MockLLMClient(default_response="It was published in 1980 [p1].")
    c1 = BaselineRAGPipeline(cfg, c1_mock, config_id="C1_conventional_rag", allow_mock=True)

    c1_responses = [c1.run_example(ex) for ex in sample_paired_examples]
    assert all(r.config_id == "C1_conventional_rag" for r in c1_responses)
    assert all(r.is_mock is True for r in c1_responses)
    assert all(r.abstained is False for r in c1_responses)
    assert c1_responses[0].cited_chunk_ids == ["p1"]
    assert "INSUFFICIENT_EVIDENCE" not in (c1_mock.calls[0]["system_prompt"] or "")

    def c2_reply(prompt: str, system_prompt: str | None) -> str:
        if "1985" in prompt:
            return f"{ABSTENTION_MARKER}: Passages contradict each other (1980 vs 1985)."
        if "MIL-STD-1815" in prompt:
            return "MIL-STD-1815 was first published in 1980 [p1]."
        return f"{ABSTENTION_MARKER}: Provided passages do not state the publication year."

    c2_mock = MockLLMClient(response_fn=c2_reply)
    c2 = BaselineRAGPipeline(cfg, c2_mock, config_id="C2_prompt_abstention_rag", allow_mock=True)
    c2_responses = [c2.run_example(ex) for ex in sample_paired_examples]

    assert "INSUFFICIENT_EVIDENCE" in (c2_mock.calls[0]["system_prompt"] or "")
    assert c2_responses[0].status == ResponseStatus.ANSWER
    assert c2_responses[0].abstained is False
    assert c2_responses[1].status == ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
    assert c2_responses[2].abstained is True
    assert c2_responses[3].abstained is True
    assert all(r.base_question_id == "T001" for r in c2_responses)


def test_c2_refusal_keeps_answer_citations_empty_and_preserves_refusal_citations(
    sample_paired_examples,
) -> None:
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    c2_mock = MockLLMClient(
        default_response=(
            f"{ABSTENTION_MARKER}: Conflicting dates in [p1] (1980) and [p2] (1985)."
        )
    )
    c2 = BaselineRAGPipeline(cfg, c2_mock, config_id="C2_prompt_abstention_rag", allow_mock=True)
    resp = c2.run_example(sample_paired_examples[3])
    assert resp.abstained is True
    assert resp.status == ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
    assert resp.cited_chunk_ids == []
    assert resp.refusal_cited_chunk_ids == ["p1", "p2"]


def test_c1_retrieve_then_generate_end_to_end(test_embedder) -> None:
    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    retriever = DenseRetriever(test_embedder, prefer_faiss=False)
    retriever.build_index(
        [
            Chunk(chunk_id="k0", doc_id="d0", text="TrustRAG uses CPU-only PyTorch on Windows.", chunk_index=0),
            Chunk(chunk_id="k1", doc_id="d1", text="Bananas grow in tropical climates.", chunk_index=0),
        ]
    )
    mock = MockLLMClient(default_response="It uses CPU-only PyTorch [k0].")
    pipeline = BaselineRAGPipeline(
        cfg, mock, config_id="C1_conventional_rag", retriever=retriever, allow_mock=True
    )
    resp = pipeline.run_query("What PyTorch build does TrustRAG use?", top_k=1)
    assert resp.retrieved_chunks[0].chunk.chunk_id == "k0"
    assert resp.cited_chunk_ids == ["k0"]
    assert "retrieval" in resp.telemetry.stage_latencies_ms
    assert "generation" in resp.telemetry.stage_latencies_ms


def test_citation_and_abstention_parsers() -> None:
    assert extract_citations("Claim A [p1] and Claim B [p2][p1].") == ["p1", "p2"]
    abstained, reason = detect_prompt_abstention("INSUFFICIENT_EVIDENCE: Missing date.")
    assert abstained is True
    assert reason == "Missing date."
    abstained2, _ = detect_prompt_abstention("The answer is 42 [p1].")
    assert abstained2 is False


def test_ollama_client_payload_and_response_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_post(self, url: str, json: dict[str, object]):
        captured["url"] = url
        captured["json"] = json
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=request,
            json={
                "model": "qwen2.5:1.5b",
                "response": "1980 [p1]",
                "prompt_eval_count": 42,
                "eval_count": 6,
                "total_duration": 150_000_000,
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    client = OllamaClient(model_name="qwen2.5:1.5b", base_url="http://localhost:11434", keep_alive="0")
    res = client.generate("Question?", system_prompt="Be concise.", temperature=0.0, max_tokens=128)
    assert captured["url"] == "http://localhost:11434/api/generate"
    assert res.text == "1980 [p1]"
    assert res.is_mock is False
    assert res.prompt_tokens == 42
    assert res.completion_tokens == 6
    assert res.total_duration_ms == 150.0
