"""Ask Your Own Question: clearly separated offline preview vs. live end-to-end TrustRAG."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ui.data_loader import DashboardData, to_repo_relative_path
from ui.theme import simple_status_badge_html

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_CORPUS_PATH = REPO_ROOT / "data/demo/independent_demo_corpus.json"
DEMO_QUESTIONS_PATH = REPO_ROOT / "data/demo/independent_demo_questions.json"
PHASE9A_NOTEBOOK_REL = "notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb"


def _load_demo_bundle() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    corpus = None
    questions = None
    if DEMO_CORPUS_PATH.is_file():
        corpus = json.loads(DEMO_CORPUS_PATH.read_text(encoding="utf-8"))
    if DEMO_QUESTIONS_PATH.is_file():
        questions = json.loads(DEMO_QUESTIONS_PATH.read_text(encoding="utf-8"))
    return corpus, questions


def _run_lexical_preview(question: str, docs: list[dict[str, Any]], top_k: int = 4) -> list[dict[str, Any]]:
    """Lightweight CPU BM25 search preview ONLY (no embeddings, no LLM, no NLI)."""
    from trustrag.end_to_end import EndToEndDocument, prepare_unique_chunks
    from trustrag.retrieval.sparse import BM25Retriever

    e2e_docs = [
        EndToEndDocument(
            doc_id=str(d["doc_id"]),
            title=str(d.get("title") or ""),
            source=str(d.get("source") or "user_supplied"),
            text=str(d["text"]),
        )
        for d in docs
        if str(d.get("text", "")).strip()
    ]
    if not e2e_docs:
        return []
    chunks = prepare_unique_chunks(e2e_docs)
    bm25 = BM25Retriever()
    bm25.build_index(chunks)
    hits = bm25.search(question, top_k=top_k)
    return [
        {
            "Rank": h.rank,
            "Source": h.chunk.metadata.get("title") or h.chunk.doc_id,
            "BM25 Score": round(float(h.sparse_score or 0.0), 3),
            "Passage": h.chunk.text,
        }
        for h in hits
    ]


def _check_live_backend() -> dict[str, Any]:
    from trustrag.end_to_end import detect_live_inference_status

    return detect_live_inference_status()


def render_ask_your_own(data: DashboardData, *, research_mode: bool = False) -> None:
    """Render the dual-track Ask Your Own Question view (safe on 8 GB Windows laptops)."""
    st.title("Ask Your Own Question" if not research_mode else "End-to-End Inference & Live Demo")
    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>Separate Track from Controlled Research Results:</strong> "
        "The completed <strong>1,200 controlled evaluations</strong> (Phase 7) used fixed evidence passages "
        "on 50 unique questions across 200 evidence scenarios. "
        "This page covers the <strong>independent end-to-end retrieval + verification track</strong> "
        "(custom documents &amp; questions). Do not treat small end-to-end demo runs as statistically validated benchmark metrics."
        "</div>",
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Execution Mode",
        [
            "Offline Preview & Independent Demo Corpus (No GPU / No Downloads)",
            "Live End-to-End Inference (Requires Compatible Loaded Backend)",
        ],
        horizontal=True,
        key="ask_exec_mode",
    )

    corpus, q_bundle = _load_demo_bundle()
    default_docs = (corpus or {}).get("documents", [])
    default_qs = (q_bundle or {}).get("questions", [])

    if mode.startswith("Offline"):
        st.markdown(
            '<div class="tr-banner-info">'
            "<strong>Offline Mode Active:</strong> Safe on CPU-only 8 GB laptops — zero model downloads, "
            "zero API keys, and zero mock AI answers disguised as live results."
            "</div>",
            unsafe_allow_html=True,
        )

        st.subheader("Run Genuine Live Inference on Google Colab (Tesla T4)")
        st.markdown(
            f"Full live end-to-end execution runs **Hybrid RRF retrieval** (`BAAI/bge-small-en-v1.5` + `BM25`), "
            f"optional **Cross-Encoder reranking**, **`Qwen/Qwen2.5-1.5B-Instruct`** (FP16), "
            f"**`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`**, and the **frozen Phase 5E uncertainty policy** "
            f"inside **`{PHASE9A_NOTEBOOK_REL}`**."
        )

        st.subheader("Preview Document Retrieval on the Independent Demo Corpus (BM25 Only)")
        st.caption(
            "This lightweight preview only shows which passages match your words using BM25 keyword search — "
            "it does **NOT** run dense embeddings, an AI writer, or verification checks."
        )

        sample_q_text = default_qs[0]["question"] if default_qs else "What time does the observatory open?"
        if default_qs:
            picked_demo = st.selectbox(
                "Pick an independent demonstration question (zero overlap with the frozen benchmark)",
                options=range(len(default_qs)),
                format_func=lambda i: f"{default_qs[i]['demo_id']} [{default_qs[i]['scenario']}] — {default_qs[i]['question']}",
                key="ask_demo_picker",
            )
            sample_q_text = default_qs[picked_demo]["question"]
            st.caption(f"Expected scenario behavior: **{default_qs[picked_demo]['expected_behavior']}** — {default_qs[picked_demo]['reference_note']}")

        user_q = st.text_input("Question to search (keyword preview only)", value=sample_q_text, key="ask_offline_q")
        if st.button("Preview matching passages (BM25 keyword search only)", key="ask_bm25_btn"):
            if not user_q.strip():
                st.warning("Please enter a question first.")
            else:
                hits = _run_lexical_preview(user_q, default_docs, top_k=4)
                if hits:
                    st.info("Lexical search preview only — NO AI answer was generated or verified.")
                    st.dataframe(pd.DataFrame(hits), use_container_width=True, hide_index=True)
                else:
                    st.warning("No matching passages found.")

        with st.expander(f"Inspect Independent Demo Corpus ({len(default_docs)} docs · {len(default_qs)} questions)", expanded=False):
            st.caption(
                f"Corpus file: `{to_repo_relative_path(DEMO_CORPUS_PATH)}` · "
                f"Questions file: `{to_repo_relative_path(DEMO_QUESTIONS_PATH)}` · "
                "Zero overlap with frozen `paired_test_200_v1_2_frozen.jsonl`."
            )
            if default_qs:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ID": q["demo_id"],
                                "Scenario": q["scenario"],
                                "Difficulty": q["difficulty"],
                                "Expected": q["expected_behavior"],
                                "Question": q["question"],
                            }
                            for q in default_qs
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        return

    # ------------------------------------------------------------------
    # Live End-to-End Inference (Strictly Backend-Gated!)
    # ------------------------------------------------------------------
    status = _check_live_backend()
    if not status["live_ready"]:
        st.warning(
            "Live end-to-end TrustRAG execution is **disabled** on this machine because a compatible "
            "live GPU/model backend is not ready. We will NOT download heavy models automatically onto "
            "an 8 GB laptop, and we will NOT substitute mock answers or an Ollama ping for genuine live inference."
        )
        with st.expander("Backend availability check details", expanded=True):
            st.markdown(
                f"- **Reason:** {status['reason']}\n"
                f"- **CUDA GPU available:** `{status['cuda_available']}` (`{status['gpu_name'] or 'none'}`)\n"
                f"- **PyTorch:** `{status['torch_version'] or 'not detected'}`\n"
                f"- **`sentence-transformers` installed:** `{status['sentence_transformers_installed']}`\n"
                f"- **`transformers` installed:** `{status['transformers_installed']}`\n"
                f"- **Ollama reachable (ping only — not full TrustRAG):** `{status['ollama_reachable']}` "
                f"(pulled models: `{status['ollama_models']}`)\n"
                f"- **Recommended live execution:** Open **`{PHASE9A_NOTEBOOK_REL}`** on Google Colab T4."
            )
        return

    st.success(f"Compatible live CUDA backend detected: **{status['gpu_name']}**. Execution runs ONLY when you click Run.")
    st.caption(
        "Models load lazily on explicit click: `BAAI/bge-small-en-v1.5`, optional "
        "`cross-encoder/ms-marco-MiniLM-L-6-v2`, `Qwen/Qwen2.5-1.5B-Instruct` (FP16), "
        "and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`."
    )

    custom_q = st.text_input("Your question", value="", placeholder="Ask something about your documents…", key="ask_live_q")
    custom_text = st.text_area(
        "Your source documents (separate multiple documents with a line containing `---`)",
        value="",
        height=180,
        placeholder="Paste document 1 here...\n---\nPaste document 2 here...",
        key="ask_live_docs",
    )
    c1, c2 = st.columns(2)
    with c1:
        ret_method = st.selectbox("Retrieval method", ["hybrid_rrf", "dense", "bm25"], index=0, key="ask_live_ret")
    with c2:
        use_rerank = st.checkbox("Enable optional Cross-Encoder reranking", value=False, key="ask_live_rerank")

    if st.button("Run genuine live TrustRAG inference", type="primary", key="ask_live_run_btn"):
        raw_parts = [p.strip() for p in custom_text.split("\n---\n") if p.strip()]
        if not custom_q.strip() or not raw_parts:
            st.error("Please enter both a question and at least one source document.")
            return
        try:
            from trustrag.end_to_end import EndToEndConfig, EndToEndDocument, EndToEndTrustRAG
            from trustrag.generation.llm_client import TransformersClient
            from trustrag.retrieval.dense import SentenceTransformerEmbedder
            from trustrag.retrieval.reranker import CrossEncoderReranker
            from trustrag.verification.nli_backend import HuggingFaceNLIBackend

            docs = [EndToEndDocument(doc_id=f"user_doc_{i}", title=f"Document {i}", text=txt) for i, txt in enumerate(raw_parts, start=1)]
            cfg = EndToEndConfig(retrieval_method=ret_method, use_reranker=use_rerank)
            embedder = SentenceTransformerEmbedder(device="cuda") if ret_method in {"dense", "hybrid_rrf"} else None
            reranker = CrossEncoderReranker(device="cuda", enabled=True) if use_rerank else None
            llm = TransformersClient(model_name="Qwen/Qwen2.5-1.5B-Instruct", device="cuda", torch_dtype="float16")
            nli = HuggingFaceNLIBackend(
                model_name="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
                device="cuda",
            )
            with st.spinner("Running real retrieval, generation, and verification on GPU…"):
                engine = EndToEndTrustRAG(cfg, llm_client=llm, nli_backend=nli, embedder=embedder, reranker=reranker, repo_root=REPO_ROOT)
                engine.index_documents(docs)
                result = engine.answer(custom_q)
        except Exception as exc:
            st.error(f"Live inference failed ({exc.__class__.__name__}): {exc}")
            return

        st.markdown(
            f'<div class="tr-card">'
            f"{simple_status_badge_html(result.response.status.value)}"
            f'<p style="font-size:0.95rem;margin:0.65rem 0 0 0;">{html.escape(result.plain_summary)}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Technical details, retrieved passages & JSON export", expanded=research_mode):
            payload = result.to_dict()
            st.json(payload)
            st.download_button(
                "Download Live Run JSON",
                json.dumps(payload, indent=2).encode("utf-8"),
                "trustrag_live_end_to_end_result.json",
                "application/json",
            )
