"""End-to-End Live Demo Replay (17 genuine Phase 9A T4 runs) & Ask Your Own Question view."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.data_loader import DashboardData, dataframe_to_csv_bytes, to_repo_relative_path
from ui.theme import (
    apply_research_theme,
    render_responsive_chart,
    simple_stat_card_html,
    simple_status_badge_html,
    status_badge_html,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_CORPUS_PATH = REPO_ROOT / "data/demo/independent_demo_corpus.json"
DEMO_QUESTIONS_PATH = REPO_ROOT / "data/demo/independent_demo_questions.json"
PHASE9A_NOTEBOOK_REL = "notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb"

_DEMO_SCENARIO_PLAIN = {
    "supported": "Clear supporting notes",
    "incomplete": "Incomplete notes",
    "missing": "Missing notes",
    "contradictory": "Conflicting notes",
}


def _load_demo_bundle() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    corpus = json.loads(DEMO_CORPUS_PATH.read_text(encoding="utf-8")) if DEMO_CORPUS_PATH.is_file() else None
    questions = json.loads(DEMO_QUESTIONS_PATH.read_text(encoding="utf-8")) if DEMO_QUESTIONS_PATH.is_file() else None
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


def _render_saved_17_runs(data: DashboardData, *, research_mode: bool) -> None:
    """Display all 17 genuine Phase 9A T4 runs honestly, including the 75% supported FRR."""
    demo_recs = data.phase9a_demo_records or []
    demo_sum = data.phase9a_demo_summary or {}
    custom = data.phase9a_custom_result
    p9c = data.phase9c_metrics or {}
    m = p9c.get("demo_16_metrics") or {}

    if not demo_recs and not custom:
        st.info("Saved Phase 9A end-to-end artifacts were not found in `experiments/artifacts/`.")
        return

    st.markdown(
        '<div class="tr-banner-info">'
        "<strong>Saved Real GPU Runs (Offline Replay · 17 Genuine Outputs):</strong> "
        "16 independent Northport end-to-end demonstrations + 1 custom solar inverter query run on "
        "Google Colab Tesla T4 (<code>is_mock=false</code>, <code>git_commit="
        f"{html.escape(str(demo_sum.get('git_commit', 'a5cc2a1')))}</code>, <code>human_verified=false</code>). "
        "Strictly separate from the <strong>1,200 controlled fixed-context evaluations</strong>."
        "</div>",
        unsafe_allow_html=True,
    )

    n_ans = int(m.get("n_answered", sum(1 for r in demo_recs if not r.get("abstained"))))
    n_tot = int(m.get("n_total", len(demo_recs)))
    cov = (n_ans / n_tot) if n_tot else 0.0
    sup_list = [r for r in demo_recs if r.get("scenario") == "supported"]
    sup_ref = sum(1 for r in sup_list if r.get("abstained"))
    sup_frr = (sup_ref / len(sup_list)) if sup_list else 0.0
    elapsed_s = float(demo_sum.get("total_elapsed_s") or m.get("total_elapsed_s") or 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        simple_stat_card_html(
            f"{n_ans} / {n_tot} ({cov:.2%})",
            "Overall answer coverage",
            "Only 1 of 16 demonstration questions received an answer.",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        simple_stat_card_html(
            f"{sup_ref} / {len(sup_list)} ({sup_frr:.0%})",
            "Supported questions refused",
            "High false refusal rate against demo labels — reported openly.",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        simple_stat_card_html(
            f"{elapsed_s:.2f} s",
            "Total runtime (16 runs)",
            f"Mean {m.get('mean_end_to_end_ms', 0):.0f} ms/query on Tesla T4 (retrieval {m.get('mean_retrieval_ms', 0):.1f} ms).",
            tone="muted",
        ),
        unsafe_allow_html=True,
    )
    custom_conf_score = ((custom or {}).get("verification_summary") or {}).get("max_conflict_score")
    k4.markdown(
        simple_stat_card_html(
            f"{float(custom_conf_score):.3f}" if custom_conf_score is not None else "—",
            "Custom query conflict score",
            "Solar inverter 5 yr vs 10 yr draft blocked in 1.71 s.",
            tone="teal",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    if not research_mode:
        st.markdown(
            '<div class="tr-card">'
            '<div class="tr-card-title">Why were 3 of 4 supported questions refused?</div>'
            "<ul style='font-size:0.89rem;line-height:1.58;margin:0;padding-left:1.25rem;'>"
            "<li><strong>Off-topic conflicts pulled into the top 4 notes (DEMO01 &amp; DEMO03):</strong> "
            "Search found the right #1 document, but also pulled in unrelated disagreeing documents "
            "(ferry speed on the rover battery question; seed-vault temperature on the fern humidity question). "
            "Because the conflict checker compared <em>every</em> retrieved pair, those unrelated disagreements triggered a holdback.</li>"
            "<li><strong>Over-cautious AI draft (DEMO04):</strong> The writing model itself said it lacked information "
            "even though the water-tower inspection schedule was literally the #1 retrieved note.</li>"
            "<li><strong>Honest note on refusal attribution:</strong> <strong>10 of 16</strong> runs were already declined natively by the writing model itself "
            "(9 challenging cases: all 4 incomplete, all 4 missing, and DEMO16 — plus 1 supported false abstention, DEMO04). "
            "Refusal alone does not prove the safety checker caught every issue.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    else:
        by_scen = m.get("by_scenario") or {}
        if by_scen:
            s_order = ["supported", "incomplete", "missing", "contradictory"]
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=s_order,
                    y=[by_scen.get(s, {}).get("answered", 0) for s in s_order],
                    name="Answered",
                    marker_color="#0F766E",
                )
            )
            fig.add_trace(
                go.Bar(
                    x=s_order,
                    y=[by_scen.get(s, {}).get("refused", 0) for s in s_order],
                    name="Refused",
                    marker_color="#D97706",
                )
            )
            fig.update_layout(barmode="stack", yaxis_range=[0, 4.7])
            fig.update_xaxes(tickangle=-15)
            render_responsive_chart(
                st,
                apply_research_theme(
                    fig,
                    title="End-to-End Northport Demo Outcomes (n = 16 · Small Qualitative Run)",
                    height=360,
                    yaxis_title="Count (of 4 per scenario)",
                    bottom_margin=104,
                ),
            )
        st.caption(
            "**Systemic finding:** `7 of 12` non-contradictory queries (`DEMO01`, `DEMO03`, `DEMO06`, "
            "`DEMO09–DEMO12`) pulled an unrelated conflicting pair into `top_k_context=4`. "
            "Counterfactually on `DEMO01`, removing the off-topic ferry conflict leaves linear risk `0.3562` "
            "(`cal_conf=0.8311`, `risk=0.1689 < 0.30`) — it would have been answered."
        )

    # Custom Solar Inverter Query Highlight
    if custom:
        st.subheader("Custom Live Inference Replay: Solar Inverter Warranty Conflict")
        badge = status_badge_html(custom["status"]) if research_mode else simple_status_badge_html(custom["status"])
        st.markdown(
            f'<div class="tr-card" style="border-left:4px solid #0F766E;">'
            f'<div class="tr-card-title">{html.escape(custom["question"])}</div>'
            f"{badge} "
            f'<span style="font-size:0.84rem;color:#475569;margin-left:0.5rem;">'
            f'End-to-end: <strong>{custom["timings_ms"]["end_to_end_query_ms"]:.1f} ms</strong> · '
            f'Retrieved: Manual A (5 yr) &amp; Bulletin B (10 yr)</span>'
            f'<p style="font-size:0.9rem;margin:0.65rem 0 0 0;">{html.escape(custom["plain_summary"])}</p>'
            f'<div class="tr-small-note">Verification blocked the model&rsquo;s hedged draft from becoming the served answer.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Inspect original solar inverter draft, conflict scores & timings", expanded=research_mode):
            st.markdown(
                f"- **Original generated draft (NOT served):** `{custom.get('generated_candidate_text')}`\n"
                f"- **Served answer:** `{custom.get('served_answer')}`\n"
                f"- **Bidirectional NLI conflict:** `min={custom['verification_summary']['max_conflict_score']:.4f}` "
                f"(`A→B={custom['conflict_pairs'][0]['score_ab']:.4f}`, `B→A={custom['conflict_pairs'][0]['score_ba']:.4f}`)\n"
                f"- **Claim status:** `{custom['claim_verifications'][0]['status']}` (`contra={custom['claim_verifications'][0]['contradiction_prob']:.4f}`) · "
                f"Citations valid: `{custom['verification_summary']['citation_correctness_rate']}` (`0/2`)\n"
                f"- **Raw risk → Cal. confidence:** `{custom['uncertainty']['raw_uncertainty']:.4f}` → `{custom['uncertainty']['calibrated_confidence']:.6f}`\n"
                f"- **Timings (ms):** `{custom['timings_ms']}`"
            )

    # All 16 Northport Demo Runs
    st.subheader("All 16 Saved End-to-End Northport Demonstrations")
    if demo_recs:
        filter_scen = st.multiselect(
            "Filter by scenario",
            ["supported", "incomplete", "missing", "contradictory"],
            default=["supported", "incomplete", "missing", "contradictory"],
            format_func=lambda s: s if research_mode else _DEMO_SCENARIO_PLAIN[s],
            key="p9c_scen_filter",
        )
        filtered = [r for r in demo_recs if r.get("scenario") in filter_scen]
        for r in filtered:
            badge = status_badge_html(r["status"]) if research_mode else simple_status_badge_html(r["status"])
            scen_lbl = r["scenario"] if research_mode else _DEMO_SCENARIO_PLAIN.get(r["scenario"], r["scenario"])
            header = f"{r['demo_id']} · {scen_lbl} · {r['question']}"
            with st.expander(header, expanded=(r["demo_id"] in {"DEMO01", "DEMO02", "DEMO03", "DEMO04"} and research_mode)):
                st.markdown(
                    f"{badge} · **Latency:** `{r['timings_ms']['end_to_end_query_ms']:.1f} ms` · "
                    f"**Expected:** `{r.get('expected_behavior')}`",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Summary:** {r['plain_summary']}")
                if research_mode:
                    st.markdown(f"**Original Draft:** `{r.get('generated_candidate_text')}`")
                    st.markdown(f"**Refusal Reason:** `{r.get('refusal_reason') or 'none'}`")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Rank": p["rank"],
                                    "Doc ID": p["doc_id"],
                                    "Fused RRF": round(float(p["fused_score"]), 5),
                                    "Dense": round(float(p["dense_score"] or 0.0), 4),
                                    "BM25": round(float(p["sparse_score"] or 0.0), 3),
                                    "Title": p.get("title", ""),
                                }
                                for p in r.get("retrieved_passages", [])
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                    if r.get("conflict_pairs"):
                        st.caption(
                            "Detected conflict pair(s): "
                            + ", ".join(
                                f"`{c['chunk_a_id']}` ↔ `{c['chunk_b_id']}` (`min={c['contradiction_score']:.4f}`)"
                                for c in r["conflict_pairs"]
                            )
                        )
                else:
                    with st.expander("Technical details (optional)", expanded=False):
                        st.markdown(
                            f"- **Raw status:** `{r['status']}`\n"
                            f"- **Original draft:** `{r.get('generated_candidate_text')}`\n"
                            f"- **Original refusal reason:** `{r.get('refusal_reason') or 'none'}`\n"
                            f"- **Retrieved docs:** `{[p['doc_id'] for p in r.get('retrieved_passages', [])]}`\n"
                            f"- **Max conflict:** `{(r.get('verification_summary') or {}).get('max_conflict_score')}` · "
                            f"**Cal. confidence:** `{(r.get('uncertainty') or {}).get('calibrated_confidence')}`"
                        )

        if research_mode:
            flat_df = pd.DataFrame((p9c.get("per_case_summary") or []))
            if not flat_df.empty:
                st.download_button(
                    "Download Phase 9C 16-Case Summary (CSV)",
                    dataframe_to_csv_bytes(flat_df),
                    "phase9c_end_to_end_16_summary.csv",
                    "text/csv",
                )


def render_ask_your_own(data: DashboardData, *, research_mode: bool = False) -> None:
    """Render saved Phase 9A replay (17 genuine runs) + backend-gated custom live mode."""
    st.title("Ask Your Own Question" if not research_mode else "End-to-End Inference & Phase 9A/9C Audit")
    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>Three Distinct Tracks — Never Mixed:</strong> "
        "<strong>(1) Controlled Phase 7 study:</strong> 1,200 fixed-context runs (50 unique questions × 200 scenarios). "
        "<strong>(2) End-to-end Northport demo:</strong> 16 genuine live Colab T4 runs (small, qualitative). "
        "<strong>(3) Custom live query:</strong> 1 solar inverter conflict test (5 yr vs 10 yr). "
        "Offline replay never pretends to be live execution."
        "</div>",
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Mode",
        [
            "Saved End-to-End Replay (17 Genuine T4 Runs · Offline)",
            "BM25 Keyword Preview on Demo Corpus (Not Live AI)",
            "Live End-to-End Inference (Requires Compatible Loaded Backend)",
        ],
        horizontal=True,
        key="ask_exec_mode",
    )

    if mode.startswith("Saved End-to-End"):
        _render_saved_17_runs(data, research_mode=research_mode)
        return

    corpus, q_bundle = _load_demo_bundle()
    default_docs = (corpus or {}).get("documents", [])
    default_qs = (q_bundle or {}).get("questions", [])

    if mode.startswith("BM25 Keyword"):
        st.markdown(
            '<div class="tr-banner-info">'
            "<strong>Keyword Search Preview Only (Offline):</strong> Safe on CPU-only 8 GB laptops — "
            "no model downloads, no AI writing model, and no verification checks."
            "</div>",
            unsafe_allow_html=True,
        )
        sample_q_text = default_qs[0]["question"] if default_qs else "What time does the observatory open?"
        if default_qs:
            picked_demo = st.selectbox(
                "Pick an independent demonstration question",
                options=range(len(default_qs)),
                format_func=lambda i: f"{default_qs[i]['demo_id']} [{default_qs[i]['scenario']}] — {default_qs[i]['question']}",
                key="ask_demo_picker",
            )
            sample_q_text = default_qs[picked_demo]["question"]
            st.caption(f"Expected scenario: **{default_qs[picked_demo]['expected_behavior']}** — {default_qs[picked_demo]['reference_note']}")

        user_q = st.text_input("Question to search (keyword preview only)", value=sample_q_text, key="ask_offline_q")
        if st.button("Preview matching passages (BM25 only)", key="ask_bm25_btn"):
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
                f"Corpus: `{to_repo_relative_path(DEMO_CORPUS_PATH)}` · "
                f"Questions: `{to_repo_relative_path(DEMO_QUESTIONS_PATH)}`"
            )
        return

    # Backend-gated Live End-to-End Inference
    status = _check_live_backend()
    if not status["live_ready"]:
        st.warning(
            "Live end-to-end TrustRAG execution is **disabled** on this machine because a compatible "
            "live GPU/model backend is not ready. Heavy models are NOT auto-downloaded onto 8 GB laptops, "
            "and mocks or Ollama pings are never substituted for live inference."
        )
        with st.expander("Backend availability check details", expanded=True):
            st.markdown(
                f"- **Reason:** {status['reason']}\n"
                f"- **CUDA GPU available:** `{status['cuda_available']}` (`{status['gpu_name'] or 'none'}`)\n"
                f"- **PyTorch:** `{status['torch_version'] or 'not detected'}`\n"
                f"- **`sentence-transformers`:** `{status['sentence_transformers_installed']}` · "
                f"**`transformers`:** `{status['transformers_installed']}`\n"
                f"- **Ollama reachable (ping only):** `{status['ollama_reachable']}` (`{status['ollama_models']}`)\n"
                f"- **Recommended live execution:** **`{PHASE9A_NOTEBOOK_REL}`** on Google Colab T4."
            )
        return

    st.success(f"Compatible live CUDA backend detected: **{status['gpu_name']}**. Execution runs ONLY when you click Run.")
    custom_q = st.text_input("Your question", value="", placeholder="Ask something about your documents…", key="ask_live_q")
    custom_text = st.text_area(
        "Your source documents (separate multiple documents with a line containing `---`)",
        value="",
        height=180,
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
