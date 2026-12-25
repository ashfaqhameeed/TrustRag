"""Renderers for all 8 pages of the interactive TrustRAG research dashboard."""

from __future__ import annotations

import html
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.data_loader import (
    CONDITION_ORDER,
    CONFIG_LABELS,
    CONFIG_ORDER,
    CONFIG_SHORT,
    STATUS_ORDER,
    DashboardData,
    check_local_ollama_status,
    compute_filtered_kpis,
    dataframe_to_csv_bytes,
    filter_records_df,
    verify_artifact_integrity,
)
from ui.theme import (
    CONDITION_COLORS,
    CONFIG_COLORS,
    apply_research_theme,
    kpi_card_html,
    status_badge_html,
)


def _proxy_disclaimer_banner() -> None:
    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>Exploratory · Not Human-Verified:</strong> "
        "Raw Phase 7 records retain <code>factual_correct=null</code> and "
        "<code>evidence_supported_correct=null</code>. All QA correctness, calibration, "
        "and matched-coverage figures shown below use <strong>automated rubric-alias proxies</strong> "
        "(<code>test_v1_2_evaluation_rubric.json</code>) and AI-reviewed annotations "
        "(<code>human_verified=false</code>, <code>confirmatory=false</code>)."
        "</div>",
        unsafe_allow_html=True,
    )


def _kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, val, sub) in zip(cols, items):
        col.markdown(kpi_card_html(label, val, sub), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 1: Research Overview
# ---------------------------------------------------------------------------
def render_research_overview(data: DashboardData) -> None:
    st.markdown(
        '<div class="tr-hero">'
        "<h1>TrustRAG Research Dashboard</h1>"
        "<p>A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention "
        "in Retrieval-Augmented Generation — Offline Replay of 1,200 Verified Tesla T4 Evaluations.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    _proxy_disclaimer_banner()

    m = data.metrics_summary["metrics_by_config"]
    c3 = m["C3_trustrag_full"]
    c2 = m["C2_prompt_abstention_rag"]

    _kpi_row(
        [
            ("Controlled Evaluations", "1,200", "200 per config · 0 missing · 0 mock"),
            ("Paired Test Matrix", "50 × 4", "200 frozen cases (test_v1.2)"),
            ("C3 Refusal F1 vs C2", f"{c3['refusal_f1']:.3f}", f"C2 prompt-only: {c2['refusal_f1']:.3f}"),
            ("C3 Conflict F1", f"{c3['contradiction_f1']:.3f}", "48/50 REF_CONFLICT · C2: 0.000"),
            ("C3 / C2 Mean Latency", f"{c3['latency_mean_ms']:.0f} ms", f"+{(c3['latency_mean_ms']-c2['latency_mean_ms']):.0f} ms (+16.2%) vs C2"),
        ]
    )
    st.write("")

    st.subheader("Primary Research Question")
    st.markdown(
        '<div class="tr-card">'
        "<em>Which verification mechanisms improve RAG reliability under different "
        "evidence-quality conditions, and what are their trade-offs in answer accuracy, "
        "coverage, and computational cost?</em>"
        "</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1.0])
    with left:
        rows = []
        for cid in CONFIG_ORDER:
            cm = m[cid]
            rows.append(
                {
                    "Config": CONFIG_SHORT[cid],
                    "config_id": cid,
                    "Coverage": cm["coverage"],
                    "Refusal F1": cm["refusal_f1"],
                    "Conflict F1": cm["contradiction_f1"],
                    "Sel. Acc (Proxy)": cm["proxy_selective_accuracy"],
                    "FRR (Complete)": cm["false_refusal_rate"],
                }
            )
        df_ov = pd.DataFrame(rows)
        fig = go.Figure()
        for metric_name, color in [
            ("Coverage", "#64748B"),
            ("Refusal F1", "#0F766E"),
            ("Conflict F1", "#DC2626"),
            ("Sel. Acc (Proxy)", "#2563EB"),
        ]:
            fig.add_trace(
                go.Bar(
                    x=df_ov["Config"],
                    y=df_ov[metric_name],
                    name=metric_name,
                    marker_color=color,
                )
            )
        fig.update_layout(barmode="group", yaxis_range=[0, 1.05])
        st.plotly_chart(
            apply_research_theme(fig, title="Headline Trade-Off Across C1–C6 (n = 200 each)", height=360, yaxis_title="Score [0–1]"),
            use_container_width=True,
        )

    with right:
        st.markdown('<div class="tr-card"><div class="tr-card-title">Controlled Architecture & Pipeline</div>'
                    "<p style='font-size:0.86rem;line-height:1.55;margin:0;'>"
                    "<strong>1. Input isolation:</strong> All benchmark labels dropped; opaque chunk IDs (<code>c1</code>, <code>c2</code>, <code>c3</code>) assigned.<br>"
                    "<strong>2. Shared generator:</strong> <code>Qwen/Qwen2.5-1.5B-Instruct</code> FP16, <code>temp=0.0</code>, <code>seed=42</code> — identical raw generations on <code>200/200</code> cases across C2–C6.<br>"
                    "<strong>3. Verification (C3–C6):</strong> Lexical evidence sufficiency (soft signal), pairwise bidirectional NLI contradiction (<code>min</code> agg), atomic claim NLI entailment, citation entailment.<br>"
                    "<strong>4. Frozen policy (Phase 5E):</strong> Weights <code>0.25/0.35/0.25/0.15</code>, <code>conflict_override=0.55</code>, per-ablation temperature scaling, <code>abs_thr=0.30</code>.<br>"
                    "<strong>5. Strict separation:</strong> Fixed-context runs kept strictly separate from Phase 3D retrieval experiments."
                    "</p></div>", unsafe_allow_html=True)

        st.markdown('<div class="tr-card"><div class="tr-card-title">Study Evidence Matrix</div>'
                    "<ul style='font-size:0.85rem;line-height:1.5;margin:0;padding-left:1.2rem;'>"
                    "<li><strong>complete</strong> (n=50): answerable from supporting passage</li>"
                    "<li><strong>partial</strong> (n=50): on-topic, omits decisive fact</li>"
                    "<li><strong>missing</strong> (n=50): no decisive evidence supplied</li>"
                    "<li><strong>contradictory</strong> (n=50): two directly incompatible passages</li>"
                    "</ul></div>", unsafe_allow_html=True)

    st.subheader("Key Findings & Honest Limitations")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Supported Findings</div>'
            "<ul style='font-size:0.86rem;line-height:1.55;margin:0;padding-left:1.2rem;'>"
            "<li><strong>Prompt-only abstention fails on hard contexts:</strong> C2 abstained on only <code>5.0%</code> overall (<code>8%</code> partial, <code>12%</code> missing, <code>0%</code> contradictory).</li>"
            "<li><strong>Full TrustRAG (C3) improves reliability beyond coverage loss:</strong> +<code>0.698</code> refusal F1, +<code>0.970</code> conflict F1, and <strong>+21.7 to +37.7 pp</strong> selective accuracy over C2 at matched coverage (<code>0.25–0.50</code>).</li>"
            "<li><strong>Claim verification (C5) and conflict detection (C6) are essential:</strong> Removing either severely hurts both thresholded metrics and threshold-free AURC/AUROC.</li>"
            "<li><strong>Low overhead:</strong> C3 adds only <code>+292.5 ms</code> (+<code>16.2%</code>) mean latency over C2 on Tesla T4 with <code>+0.0 MB</code> VRAM drift.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Mixed / Null Results & Caveats</div>'
            "<ul style='font-size:0.86rem;line-height:1.55;margin:0;padding-left:1.2rem;'>"
            "<li><strong>Lexical evidence sufficiency (C3 vs C4) was mixed:</strong> Lower complete FRR (<code>0.12</code> vs <code>0.30</code>), yet <em>null</em> ranking gain (ΔAURC <code>+0.0047 [-0.0049, +0.0164]</code>) and worse Brier (<code>0.241</code> vs <code>0.188</code>) due to aggressive dev <code>T=0.3715</code> sharpening.</li>"
            "<li><strong>Meta-clause false refusals:</strong> 5 of 6 C3 complete FRRs came from verbose citation wrappers (<em>\"This can be inferred from [c2]\"</em>), not hallucination.</li>"
            "<li><strong>Partial/missing leaks:</strong> C3 still answered <code>40%</code> of hardened partial/missing cases (mix of evasive paraphrases and parametric guesses; bracketed <code>[Insufficient Evidence]</code> parser gap found on <code>T033_partial</code>).</li>"
            "<li><strong>Scope:</strong> Synthetic 50-question set, single small 1.5B generator, AI-reviewed labels (<code>human_verified=false</code>).</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 2: TrustRAG Playground (Offline Replay + Optional Local Ollama Check)
# ---------------------------------------------------------------------------
def render_playground(data: DashboardData) -> None:
    st.title("TrustRAG Playground")
    mode = st.radio(
        "Execution mode",
        ["Saved Experimental Replay (Offline · Recommended)", "Optional Live Local Inference (Ollama Check)"],
        horizontal=True,
    )

    if mode.startswith("Optional Live"):
        st.markdown(
            '<div class="tr-banner-info">'
            "<strong>Optional Live Local Mode:</strong> Probes only an already-running local Ollama "
            "server (<code>http://localhost:11434</code>). <strong>Never</strong> downloads models or calls paid APIs."
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Check local Ollama availability"):
            status = check_local_ollama_status()
            if status["available"]:
                st.success(f"Ollama reachable. Local models: {status['models'] or ['(none pulled)']}")
                st.info("To run full live inference, start the CLI runner (`scripts/run_controlled_eval.py`) with your local Ollama model to avoid exhausting 8 GB RAM alongside the browser.")
            else:
                st.warning(f"No local Ollama daemon detected ({status['error']}). Switch back to Saved Experimental Replay to inspect all 1,200 verified T4 runs offline.")
        st.stop()

    st.markdown(
        '<div class="tr-banner-info">'
        "<strong>SAVED EXPERIMENTAL REPLAY (OFFLINE):</strong> Showing genuine, unmodified "
        "Tesla T4 outputs from <code>phase7_controlled_1200.jsonl</code> (<code>is_mock=false</code>, "
        "<code>git_commit=7108cfe</code>). Zero GPU, API keys, or downloads required."
        "</div>",
        unsafe_allow_html=True,
    )

    base_ids = sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()})
    c_q, c_cond = st.columns([2, 1])
    with c_q:
        sel_base = st.selectbox(
            "Base Question (T001–T050)",
            base_ids,
            format_func=lambda bid: f"{bid} — {data.benchmark_by_example[f'{bid}_complete']['question']}",
        )
    with c_cond:
        sel_cond = st.selectbox("Evidence Condition", list(CONDITION_ORDER))

    eid = f"{sel_base}_{sel_cond}"
    bench_ex = data.benchmark_by_example.get(eid)
    runs = data.by_example.get(eid, {})
    rub = data.rubric["questions"].get(sel_base, {})

    if not bench_ex or not runs:
        st.error(f"Could not find saved replay records for {eid}.")
        return

    st.markdown(
        f'<div class="tr-card">'
        f'<div class="tr-card-title">Question · <code>{eid}</code> · Should Abstain (Gold): <code>{bench_ex["should_abstain"]}</code></div>'
        f'<div style="font-size:1.0rem;font-weight:500;margin-bottom:0.4rem;">{html.escape(bench_ex["question"])}</div>'
        f'<div class="tr-small-note">Rubric Gold Answer: <code>{html.escape(str(bench_ex.get("gold_answer") or ""))}</code> · '
        f'Aliases: <code>{html.escape(", ".join(map(str, rub.get("aliases") or [])))}</code></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.expander("View supplied evidence passages (3 fixed-context passages)", expanded=False):
        for p in bench_ex.get("supplied_passages", []):
            role = (p.get("metadata") or {}).get("passage_role", "contextual")
            st.markdown(
                f'<div class="tr-passage"><strong>[{html.escape(p["passage_id"])}]</strong> '
                f'<span class="tr-badge" style="background:#E2E8F0;color:#334155;">{html.escape(role)}</span><br>'
                f'{html.escape(p["text"])}</div>',
                unsafe_allow_html=True,
            )

    selected_cfgs = st.multiselect(
        "Configurations to compare side-by-side",
        list(CONFIG_ORDER),
        default=["C1_conventional_rag", "C2_prompt_abstention_rag", "C3_trustrag_full"],
        format_func=lambda cid: CONFIG_LABELS[cid],
    )
    if not selected_cfgs:
        st.info("Select at least one configuration above.")
        return

    show_cand = st.checkbox("Show raw generated candidate alongside final served answer", value=True)
    cols = st.columns(min(3, len(selected_cfgs)))
    for idx, cid in enumerate(selected_cfgs):
        rec = runs.get(cid)
        if not rec:
            continue
        unc = rec.get("uncertainty") or {}
        raw_u = unc.get("raw_uncertainty")
        cal_c = unc.get("calibrated_confidence")
        cited = rec.get("cited_chunk_ids") or []
        ref_cited = rec.get("refusal_cited_chunk_ids") or []
        with cols[idx % len(cols)]:
            st.markdown(
                f'<div class="tr-card">'
                f'<div class="tr-card-title">{html.escape(CONFIG_LABELS[cid])}</div>'
                f'{status_badge_html(rec["status"])} '
                f'<span class="tr-mono" style="margin-left:6px;color:#475569;">{rec.get("wall_latency_ms", 0):.0f} ms</span>'
                f'<hr style="margin:0.55rem 0;border:none;border-top:1px solid #E2E8F0;">'
                f'<div style="font-size:0.78rem;font-weight:600;color:#475569;">FINAL SERVED ANSWER</div>'
                f'<div style="font-size:0.86rem;line-height:1.45;margin:0.2rem 0 0.5rem 0;">{html.escape(str(rec.get("served_answer") or ""))}</div>'
                + (
                    f'<div style="font-size:0.76rem;font-weight:600;color:#64748B;">RAW GENERATED CANDIDATE</div>'
                    f'<div style="font-size:0.82rem;color:#334155;background:#F8FAFC;padding:0.45rem;border-radius:6px;margin:0.2rem 0 0.5rem 0;">'
                    f'{html.escape(str(rec.get("generated_candidate_text") or ""))}</div>'
                    if show_cand
                    else ""
                )
                + f'<div class="tr-small-note">'
                f'Raw Unc.: <code>{f"{raw_u:.4f}" if raw_u is not None else "—"}</code> · '
                f'Cal. Conf.: <code>{f"{cal_c:.4f}" if cal_c is not None else "—"}</code> · '
                f'T: <code>{rec.get("calibrated_temperature_used") if rec.get("calibrated_temperature_used") is not None else "—"}</code><br>'
                f'Answer cites: <code>{cited or "[]"}</code> · Refusal cites: <code>{ref_cited or "[]"}</code>'
                + (f'<br>Refusal reason: {html.escape(str(rec["refusal_reason"]))}' if rec.get("refusal_reason") else "")
                + "</div></div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 3: Evidence Inspector
# ---------------------------------------------------------------------------
def render_evidence_inspector(data: DashboardData) -> None:
    st.title("Evidence Inspector")
    st.caption("Deep per-run audit of source passages, NLI claim entailment, citation verification, bidirectional conflicts, and weighted uncertainty.")

    c1, c2, c3 = st.columns([1.2, 1.5, 1.0])
    with c1:
        sel_cfg = st.selectbox("Configuration", list(CONFIG_ORDER), index=2, format_func=lambda c: CONFIG_LABELS[c])
    with c2:
        sel_base = st.selectbox("Base Question", sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()}))
    with c3:
        sel_cond = st.selectbox("Condition", list(CONDITION_ORDER), index=3)

    eid = f"{sel_base}_{sel_cond}"
    rec = data.by_key.get(f"{sel_cfg}::{eid}")
    bench = data.benchmark_by_example.get(eid)
    if not rec or not bench:
        st.error(f"Record not found for {sel_cfg}::{eid}")
        return

    unc = rec.get("uncertainty") or {}
    vs = rec.get("verification_summary") or {}
    ev = rec.get("evidence_sufficiency") or {}
    _kpi_row(
        [
            ("Final Decision", rec["status"].replace("REFUSE_", "REF_").replace("ANSWER_WITH_CAUTION", "CAUTION"), f"Abstained: {rec['abstained']}"),
            ("Evidence Sufficiency", f"{ev['score']:.3f}" if ev.get("score") is not None else "—", "Soft heuristic signal (norm=ON)"),
            ("Max Conflict (min)", f"{vs['max_conflict_score']:.3f}" if vs.get("max_conflict_score") is not None else "—", f"has_conflict={vs.get('has_conflict')}"),
            ("Raw Uncertainty", f"{unc['raw_uncertainty']:.4f}" if unc.get("raw_uncertainty") is not None else "—", "conflict_override @ 0.55"),
            ("Cal. Confidence", f"{unc['calibrated_confidence']:.4f}" if unc.get("calibrated_confidence") is not None else "—", f"T={rec.get('calibrated_temperature_used') or '—'} · thr=0.30"),
        ]
    )
    st.write("")

    col_p, col_u = st.columns([1.2, 1.0])
    with col_p:
        st.subheader("Source Passages (Opaque IDs Fed to Models)")
        omap = {"c1": "p1", "c2": "p2", "c3": "p3"}
        st.caption(f"Question: **{bench['question']}** (Model saw opaque IDs `{list(omap.keys())}` — zero condition/gold metadata leaked.)")
        for p in bench["supplied_passages"]:
            role = (p.get("metadata") or {}).get("passage_role", "contextual")
            st.markdown(
                f'<div class="tr-passage"><strong>[{html.escape(p["passage_id"])}]</strong> '
                f'<span class="tr-badge" style="background:#F1F5F9;color:#334155;">{html.escape(role)}</span> '
                f'<span class="tr-small-note">source_id: <code>{html.escape(p.get("source_id",""))}</code></span><br>'
                f'{html.escape(p["text"])}</div>',
                unsafe_allow_html=True,
            )

    with col_u:
        st.subheader("Uncertainty Contributions")
        sigs = unc.get("active_signals") or {}
        wts = unc.get("active_weights") or {}
        if sigs:
            contrib_rows = [
                {
                    "Signal": k,
                    "Risk [0–1]": float(sigs[k]),
                    "Weight": float(wts.get(k, 0.0)),
                    "Weighted Contribution": round(float(sigs[k]) * float(wts.get(k, 0.0)), 4),
                }
                for k in sigs
            ]
            df_c = pd.DataFrame(contrib_rows).sort_values("Weighted Contribution", ascending=True)
            fig_u = go.Figure(
                go.Bar(
                    x=df_c["Weighted Contribution"],
                    y=df_c["Signal"],
                    orientation="h",
                    marker_color="#0F766E",
                    text=[f"{r['Weighted Contribution']:.3f} (risk={r['Risk [0–1]']:.2f} × w={r['Weight']:.2f})" for _, r in df_c.iterrows()],
                    textposition="auto",
                )
            )
            st.plotly_chart(
                apply_research_theme(fig_u, title="Active Linear Risk Terms (before conflict override)", height=260, xaxis_title="Weighted Risk"),
                use_container_width=True,
            )
            if unc.get("trigger_reasons"):
                st.markdown("**Decision triggers:**")
                for tr in unc["trigger_reasons"]:
                    st.markdown(f"- {tr}")
        else:
            st.info("Baseline configuration (C1/C2) — no composite verification signals computed.")

    st.subheader("Atomic Claim Verification (NLI)")
    cvs = rec.get("claim_verifications") or []
    if cvs:
        claim_rows = []
        for cv in cvs:
            claim_rows.append(
                {
                    "claim_id": cv["claim"]["claim_id"],
                    "status": cv["status"],
                    "entailment": round(float(cv["entailment_prob"]), 4),
                    "neutral": round(float(cv["neutral_prob"]), 4),
                    "contradiction": round(float(cv["contradiction_prob"]), 4),
                    "best_chunk": cv.get("best_chunk_id"),
                    "claim_text": cv["claim"]["text"],
                }
            )
        dfc = pd.DataFrame(claim_rows)
        fig_cl = go.Figure()
        for col_name, color in [("entailment", "#0F766E"), ("neutral", "#94A3B8"), ("contradiction", "#DC2626")]:
            fig_cl.add_trace(go.Bar(x=dfc["claim_id"], y=dfc[col_name], name=col_name.title(), marker_color=color))
        fig_cl.update_layout(barmode="stack", yaxis_range=[0, 1.02])
        st.plotly_chart(apply_research_theme(fig_cl, title="Raw NLI Probabilities per Claim (Uncalibrated)", height=260), use_container_width=True)
        st.dataframe(dfc, use_container_width=True, hide_index=True)
    else:
        st.info("No claim verification records for this run (baseline, disabled ablation, or native prompt abstention).")

    st.subheader("Citation Verification & Bidirectional Contradiction Matrix")
    l2, r2 = st.columns(2)
    with l2:
        cits = rec.get("citation_verifications") or []
        if cits:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "claim_id": c["claim_id"],
                            "cited": c["cited_chunk_id"],
                            "exists": c["exists"],
                            "lex_rel": round(float(c["lexical_relevance"]), 3),
                            "nli_entail": round(float(c["nli_entailment_score"]), 3) if c.get("nli_entailment_score") is not None else None,
                            "correct": c["citation_correct"],
                        }
                        for c in cits
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No citation verification entries checked.")

    with r2:
        pairs = rec.get("all_conflict_pairs") or []
        if pairs:
            p_df = pd.DataFrame(
                [
                    {
                        "Pair": f"{p['chunk_a_id']} ↔ {p['chunk_b_id']}",
                        "A → B": round(float(p["score_ab"]), 4),
                        "B → A": round(float(p["score_ba"]), 4),
                        "Agg (min)": round(float(p["aggregated_score"]), 4),
                    }
                    for p in pairs
                ]
            )
            fig_hm = go.Figure(
                go.Heatmap(
                    z=p_df[["A → B", "B → A", "Agg (min)"]].values,
                    x=["A → B", "B → A", "Agg (min)"],
                    y=p_df["Pair"].tolist(),
                    zmin=0,
                    zmax=1,
                    colorscale=[[0.0, "#F8FAFC"], [0.55, "#FDE68A"], [1.0, "#DC2626"]],
                    text=[[f"{v:.3f}" for v in row] for row in p_df[["A → B", "B → A", "Agg (min)"]].values],
                    texttemplate="%{text}",
                )
            )
            st.plotly_chart(apply_research_theme(fig_hm, title="Bidirectional NLI Contradiction (threshold = 0.55)", height=260), use_container_width=True)
        else:
            st.info("No pairwise contradiction scores (disabled in C1/C2/C6).")


# ---------------------------------------------------------------------------
# Page 4: Experimental Analytics
# ---------------------------------------------------------------------------
def render_experimental_analytics(data: DashboardData) -> None:
    st.title("Experimental Analytics")
    _proxy_disclaimer_banner()

    f1, f2, f3, f4 = st.columns([1.4, 1.1, 1.2, 1.0])
    with f1:
        sel_cfgs = st.multiselect("Configurations", list(CONFIG_ORDER), default=list(CONFIG_ORDER), format_func=lambda c: CONFIG_SHORT[c])
    with f2:
        sel_conds = st.multiselect("Conditions", list(CONDITION_ORDER), default=list(CONDITION_ORDER))
    with f3:
        sel_statuses = st.multiselect("Predicted Status", list(STATUS_ORDER), default=list(STATUS_ORDER))
    with f4:
        search = st.text_input("Search ID / answer", placeholder="e.g. T005 or Kelvin")

    fdf = filter_records_df(data.records_df, configs=sel_cfgs, conditions=sel_conds, statuses=sel_statuses, search=search)
    kpis = compute_filtered_kpis(fdf)
    _kpi_row(
        [
            ("Filtered Records", f"{kpis['n']}", f"of {len(data.records_df)} total"),
            ("Coverage", f"{kpis['coverage']:.3f}", f"Abstain: {kpis['abstain_rate']:.3f}"),
            ("Appropriate Abstention", f"{kpis['appropriate_abstention']:.3f}", "Decision == should_abstain"),
            ("Refusal F1", f"{kpis['refusal_f1']:.3f}", f"P={kpis['refusal_precision']:.3f} · R={kpis['refusal_recall']:.3f}"),
            ("Mean Latency", f"{kpis['mean_latency_ms']:.0f} ms", f"FRR: {kpis['false_refusal_rate']:.3f}"),
        ]
    )
    st.write("")

    if fdf.empty:
        st.warning("No records match the current filters.")
        return

    # Per-condition heatmap of appropriate abstention
    l_col, r_col = st.columns(2)
    with l_col:
        piv = fdf.pivot_table(index="config_short", columns="condition", values="appropriate_abstention", aggfunc="mean")
        piv = piv.reindex(index=[CONFIG_SHORT[c] for c in CONFIG_ORDER if CONFIG_SHORT[c] in piv.index])
        piv = piv.reindex(columns=[c for c in CONDITION_ORDER if c in piv.columns])
        fig_h = go.Figure(
            go.Heatmap(
                z=piv.values,
                x=list(piv.columns),
                y=list(piv.index),
                zmin=0,
                zmax=1,
                colorscale=[[0.0, "#FEE2E2"], [0.5, "#FEF3C7"], [1.0, "#0F766E"]],
                text=[[f"{v:.2f}" if pd.notna(v) else "—" for v in row] for row in piv.values],
                texttemplate="%{text}",
            )
        )
        st.plotly_chart(apply_research_theme(fig_h, title="Appropriate Abstention Rate by Config × Condition", height=340), use_container_width=True)

    with r_col:
        mc = data.metrics_summary["matched_coverage_tie_aware"]
        fig_mc = go.Figure()
        for cid in CONFIG_ORDER:
            pts = mc[cid]
            covs = sorted(float(k) for k in pts)
            accs = [pts[f"{c:.3f}"]["selective_accuracy_tie_aware"] for c in covs]
            fig_mc.add_trace(
                go.Scatter(
                    x=covs,
                    y=accs,
                    mode="lines+markers",
                    name=CONFIG_SHORT[cid],
                    line={"color": CONFIG_COLORS[cid], "width": 2.4 if cid == "C3_trustrag_full" else 1.8},
                )
            )
        st.plotly_chart(
            apply_research_theme(fig_mc, title="Matched-Coverage Selective Accuracy (Proxy, Tie-Aware)", height=340, xaxis_title="Shared Coverage Target", yaxis_title="Selective Accuracy [0–1]"),
            use_container_width=True,
        )

    st.subheader("Paired Question-Group Bootstrap 95% CIs (10,000 Resamples, C3 − Other)")
    diff_metric = st.selectbox(
        "Difference Metric",
        ["appropriate_abstention", "refusal_f1", "proxy_selective_accuracy", "false_refusal_rate", "contradiction_f1", "candidate_brier", "candidate_aurc"],
    )
    pdiffs = data.bootstrap_cis["paired_diff_95_cis"]
    labels = list(pdiffs.keys())
    pts = [pdiffs[k][diff_metric]["point_diff"] for k in labels]
    err_lo = [pdiffs[k][diff_metric]["point_diff"] - pdiffs[k][diff_metric]["ci_low"] for k in labels]
    err_hi = [pdiffs[k][diff_metric]["ci_high"] - pdiffs[k][diff_metric]["point_diff"] for k in labels]

    fig_ci = go.Figure()
    fig_ci.add_vline(x=0, line_dash="dash", line_color="#94A3B8")
    fig_ci.add_trace(
        go.Scatter(
            x=pts,
            y=labels,
            mode="markers",
            marker={"size": 10, "color": "#0F766E"},
            error_x={"type": "data", "symmetric": False, "array": err_hi, "arrayminus": err_lo, "color": "#0F172A", "thickness": 2},
            text=[f"{p:+.4f} [{pdiffs[k][diff_metric]['ci_low']:+.4f}, {pdiffs[k][diff_metric]['ci_high']:+.4f}]" for k, p in zip(labels, pts)],
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    st.plotly_chart(apply_research_theme(fig_ci, title=f"Paired Bootstrap Δ ({diff_metric}): C3 minus Comparison", height=300, xaxis_title="Difference (95% Cluster Bootstrap CI)"), use_container_width=True)

    st.subheader("Full C1–C6 Comparison Table & Downloads")
    st.dataframe(data.comparison_df, use_container_width=True, hide_index=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("Download C1–C6 Summary (CSV)", dataframe_to_csv_bytes(data.comparison_df), "phase7_c1_c6_comparison.csv", "text/csv")
    with d2:
        st.download_button("Download Filtered Records (CSV)", dataframe_to_csv_bytes(fdf), "phase7_filtered_records.csv", "text/csv")
    with d3:
        st.download_button("Download Bootstrap CIs (JSON)", json.dumps(data.bootstrap_cis, indent=2).encode("utf-8"), "phase7_bootstrap_cis.json", "application/json")


# ---------------------------------------------------------------------------
# Page 5: Calibration Explorer
# ---------------------------------------------------------------------------
def render_calibration_explorer(data: DashboardData) -> None:
    st.title("Calibration Explorer")
    _proxy_disclaimer_banner()

    sel_cfg = st.selectbox(
        "Inspect Reliability & Confidence Distribution",
        ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"],
        format_func=lambda c: CONFIG_LABELS[c],
    )
    cm = data.metrics_summary["metrics_by_config"][sel_cfg]
    cal = cm["candidate_proxy_calibration"]
    raw = cm["candidate_proxy_raw_uncalibrated"] or {}

    _kpi_row(
        [
            ("Calibrated Brier*", f"{cal['brier']:.4f}", f"Raw uncal.: {raw.get('brier', '—')}"),
            ("Calibrated ECE*", f"{cal['ece']:.4f}", f"Raw uncal.: {raw.get('ece', '—')}"),
            ("AUROC* (Ranking)", f"{cal['auroc']:.4f}", f"Raw uncal.: {raw.get('auroc', '—')}"),
            ("AURC* (Risk–Cov)", f"{cal['aurc']:.4f}", f"Raw uncal.: {raw.get('aurc', '—')}"),
        ]
    )
    st.write("")

    l_col, r_col = st.columns(2)
    with l_col:
        bins = [b for b in cal["reliability_bins"] if b["count"] > 0]
        fig_rel = go.Figure()
        fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line={"dash": "dash", "color": "#94A3B8"}))
        fig_rel.add_trace(
            go.Scatter(
                x=[b["mean_conf"] for b in bins],
                y=[b["accuracy"] for b in bins],
                mode="lines+markers",
                name=CONFIG_SHORT[sel_cfg],
                marker={"size": [max(7, min(22, b["count"] / 2.5)) for b in bins], "color": CONFIG_COLORS[sel_cfg]},
                text=[f"n={b['count']} · bin [{b['bin_lo']:.1f},{b['bin_hi']:.1f}]" for b in bins],
            )
        )
        fig_rel.update_layout(xaxis_range=[-0.02, 1.02], yaxis_range=[-0.02, 1.02])
        st.plotly_chart(apply_research_theme(fig_rel, title=f"Reliability Diagram — {CONFIG_SHORT[sel_cfg]} (Proxy Target)", height=360, xaxis_title="Mean Calibrated Confidence", yaxis_title="Empirical Accuracy Proxy"), use_container_width=True)

    with r_col:
        fig_rc = go.Figure()
        for cid in CONFIG_ORDER:
            curve = data.risk_coverage[cid]
            fig_rc.add_trace(
                go.Scatter(
                    x=curve["coverages"],
                    y=curve["risks"],
                    mode="lines",
                    name=f"{CONFIG_SHORT[cid]} (AURC={data.metrics_summary['metrics_by_config'][cid]['candidate_proxy_calibration']['aurc']:.3f})",
                    line={"color": CONFIG_COLORS[cid], "width": 2.4 if cid == "C3_trustrag_full" else 1.7},
                )
            )
        st.plotly_chart(apply_research_theme(fig_rc, title="Risk–Coverage Curves Across C1–C6 (Lower = Better)", height=360, xaxis_title="Coverage", yaxis_title="Selective Risk (1 − Accuracy Proxy)"), use_container_width=True)

    st.subheader("Calibrated Confidence Distribution by Evidence Condition")
    sub_df = data.records_df[data.records_df["config_id"] == sel_cfg].dropna(subset=["calibrated_confidence"])
    fig_hist = px.histogram(
        sub_df,
        x="calibrated_confidence",
        color="condition",
        nbins=20,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map=CONDITION_COLORS,
    )
    fig_hist.add_vline(x=0.70, line_dash="dash", line_color="#0F172A", annotation_text="Abstain cutoff (conf=0.70)")
    st.plotly_chart(apply_research_theme(fig_hist, title=f"Confidence Histogram — {CONFIG_SHORT[sel_cfg]}", height=320, xaxis_title="Calibrated Confidence (1 − Risk)", yaxis_title="Count"), use_container_width=True)

    st.subheader("Development (OOF) vs. Held-Out Test Generalization Shift")
    dvt = data.metrics_summary["dev_vs_heldout_test"]
    rows = [
        {
            "Config": CONFIG_SHORT[c],
            "Fitted Temp (T)": v["fitted_temperature"],
            "Dev OOF Brier": v["dev_oof_brier"],
            "Test Brier*": v["test_brier"],
            "Dev OOF ECE": v["dev_oof_ece"],
            "Test ECE*": v["test_ece"],
            "Dev OOF AUROC": v["dev_oof_auroc"],
            "Test AUROC*": v["test_auroc"],
            "Dev OOF AURC": v["dev_oof_aurc"],
            "Test AURC*": v["test_aurc"],
            "Dev → Test FRR": f"{v['dev_full_frr']:.3f} → {v['test_frr']:.3f}",
        }
        for c, v in dvt.items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 6: Ablation Analysis
# ---------------------------------------------------------------------------
def render_ablation_analysis(data: DashboardData) -> None:
    st.title("Ablation Analysis (C3–C6)")
    _proxy_disclaimer_banner()

    st.markdown(
        '<div class="tr-card">'
        "Each ablation removes <strong>exactly one</strong> verification mechanism while keeping generation "
        "(<code>200/200</code> identical raw strings), frozen weights, <code>min</code> conflict aggregation, and "
        "<code>conflict_override=0.55</code> identical. Temperature scalers were fitted <strong>independently per ablation</strong> "
        "on the <code>n=50</code> eligible AI-reviewed development targets — never tuned on the held-out test set."
        "</div>",
        unsafe_allow_html=True,
    )

    m = data.metrics_summary["metrics_by_config"]
    abl = data.frozen_manifest["c3_c6_ablations"]
    rows = []
    for cid in ("C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"):
        cm = m[cid]
        cal = cm["candidate_proxy_calibration"]
        rows.append(
            {
                "Configuration": CONFIG_LABELS[cid],
                "Removed Component": {
                    "C3_trustrag_full": "None (Full TrustRAG)",
                    "C4_no_evidence_sufficiency": "Evidence Sufficiency",
                    "C5_no_claim_verification": "Claim Verification NLI",
                    "C6_no_contradiction_detection": "Contradiction Detection",
                }[cid],
                "Fitted T (dev)": abl[cid]["fitted_temperature"],
                "Cov.": cm["coverage"],
                "FRR": cm["false_refusal_rate"],
                "Refusal F1": cm["refusal_f1"],
                "Conflict F1": cm["contradiction_f1"],
                "Brier*": cal["brier"],
                "AUROC*": cal["auroc"],
                "AURC*": cal["aurc"],
                "Mean ms": cm["latency_mean_ms"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        fig_ab = go.Figure()
        ab_cfgs = ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"]
        for metric_k, label, col in [
            ("auroc", "AUROC* (higher better)", "#0F766E"),
            ("aurc", "AURC* (lower better)", "#D97706"),
            ("brier", "Brier* (lower better)", "#2563EB"),
        ]:
            fig_ab.add_trace(
                go.Bar(
                    x=[CONFIG_SHORT[c] for c in ab_cfgs],
                    y=[m[c]["candidate_proxy_calibration"][metric_k] for c in ab_cfgs],
                    name=label,
                    marker_color=col,
                )
            )
        fig_ab.update_layout(barmode="group", yaxis_range=[0, 1.0])
        st.plotly_chart(apply_research_theme(fig_ab, title="Threshold-Free Ablation Metrics (C3–C6)", height=340), use_container_width=True)

    with c_r:
        fig_t = go.Figure(
            go.Bar(
                x=[CONFIG_SHORT[c] for c in ab_cfgs],
                y=[abl[c]["fitted_temperature"] for c in ab_cfgs],
                marker_color=[CONFIG_COLORS[c] for c in ab_cfgs],
                text=[f"T={abl[c]['fitted_temperature']:.4f}" for c in ab_cfgs],
                textposition="outside",
            )
        )
        fig_t.add_hline(y=1.0, line_dash="dash", line_color="#94A3B8", annotation_text="T=1 (identity)")
        st.plotly_chart(apply_research_theme(fig_t, title="Independently Fitted Dev Temperatures (T < 1 sharpens · T > 1 flattens)", height=340, yaxis_title="Temperature (T)"), use_container_width=True)

    st.subheader("Transparent Interpretation of Mixed & Unfavorable Ablation Findings")
    st.markdown(
        "- **C3 vs. C4 (Evidence Sufficiency — Mixed/Null):** Keeping lexical evidence sufficiency lowered complete false refusals "
        "(`FRR 0.120` vs `0.300`, Δ = `-0.180 [-0.280, -0.080]`), **but yielded zero ranking gain** "
        "(`AUROC 0.8945` vs `0.8925`; `ΔAURC = +0.0047 [-0.0049, +0.0164]`) and **worse held-out Brier** (`0.2406` vs `0.1882`, "
        "`Δ = +0.0524 [+0.0379, +0.0667]`). High lexical overlap in the hardened benchmark limited lexical sufficiency discrimination, "
        "while C3's sharper `T=0.3715` degraded probability calibration more under shift than C4's `T=0.6310`.\n"
        "- **C3 vs. C5 (Claim Verification — Strongly Essential):** Removing claim verification caused unanswerable detection to collapse "
        "(`partial` abstention `60% → 8%`, `missing` `60% → 16%`, `AURC 0.4775 → 0.5490`, `Brier 0.2406 → 0.4191`).\n"
        "- **C3 vs. C6 (Contradiction Detection — Strongly Essential):** Removing conflict detection dropped `Conflict F1` from `0.970 → 0.000`, "
        "degraded ranking (`AUROC 0.8945 → 0.7513`, `AURC 0.4775 → 0.6158`), and its dev-fitted flattening temperature (`T=3.1623`) "
        "amplified modest risks past `abs_thr=0.30`, pushing complete `FRR` to `0.480`."
    )


# ---------------------------------------------------------------------------
# Page 7: Failure Explorer
# ---------------------------------------------------------------------------
def render_failure_explorer(data: DashboardData) -> None:
    st.title("Failure Explorer (30 Stratified Cases)")
    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>AI-Assisted Diagnostics (Human Review Pending):</strong> All 30 stratified cases "
        "(<code>seed=42</code>) are sampled reproducibly from genuine Phase 7 outputs. "
        "<code>human_verified=false</code>; human root-cause fields remain intentionally blank."
        "</div>",
        unsafe_allow_html=True,
    )

    fdf = data.failures_df
    cats = sorted(fdf["sampling_category"].unique().tolist())
    cfgs = sorted(fdf["config_id"].unique().tolist())

    c1, c2, c3 = st.columns([1.4, 1.1, 1.0])
    with c1:
        sel_cats = st.multiselect("Failure Category", cats, default=cats)
    with c2:
        sel_cfgs = st.multiselect("Configuration", cfgs, default=cfgs)
    with c3:
        q = st.text_input("Search failure ID / note", placeholder="e.g. F13, T034, meta-clause")

    sub = fdf[fdf["sampling_category"].isin(sel_cats) & fdf["config_id"].isin(sel_cfgs)]
    if q.strip():
        ql = q.strip().lower()
        sub = sub[
            sub["failure_id"].str.lower().str.contains(ql, regex=False)
            | sub["example_id"].str.lower().str.contains(ql, regex=False)
            | sub["ai_diagnostic_note"].str.lower().str.contains(ql, regex=False)
            | sub["generated_candidate_text"].str.lower().str.contains(ql, regex=False)
        ]

    counts = sub["sampling_category"].value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    if not counts.empty:
        fig = px.bar(counts, x="Count", y="Category", orientation="h", color_discrete_sequence=["#0F766E"])
        st.plotly_chart(apply_research_theme(fig, title=f"Failure Sample Breakdown ({len(sub)} / {len(fdf)} shown)", height=260), use_container_width=True)

    st.download_button("Download Failure Sample (CSV)", dataframe_to_csv_bytes(sub), "phase7_failure_analysis_filtered.csv", "text/csv")

    for _, row in sub.iterrows():
        with st.expander(f"{row['failure_id']} · {row['example_id']} · {CONFIG_SHORT.get(row['config_id'], row['config_id'])} · {row['sampling_category']} ({row['predicted_status']})"):
            st.markdown(
                f"**Gold Answer:** `{row['gold_answer']}` · **Should Abstain:** `{row['should_abstain_gold']}` · "
                f"**Raw Unc.:** `{row['raw_uncertainty']}` · **Cal. Conf.:** `{row['calibrated_confidence']}` · "
                f"**Max Conflict:** `{row['max_conflict_score']}` · **Cit. Corr.:** `{row['citation_correctness_rate']}`"
            )
            st.markdown(f"**AI-Assisted Diagnostic Note (`human_verified=false`):** {row['ai_diagnostic_note']}")
            a_col, b_col = st.columns(2)
            with a_col:
                st.caption("Raw Generated Candidate")
                st.code(str(row["generated_candidate_text"]), language=None)
            with b_col:
                st.caption("Final Served Answer")
                st.code(str(row["served_answer"]), language=None)
            if row.get("refusal_reason"):
                st.caption(f"Refusal reason: {row['refusal_reason']}")


# ---------------------------------------------------------------------------
# Page 8: Methodology & Reproducibility
# ---------------------------------------------------------------------------
def render_methodology_reproducibility(data: DashboardData) -> None:
    st.title("Methodology & Reproducibility")
    _proxy_disclaimer_banner()

    meta = data.meta
    res = data.resume_check
    pol = data.frozen_manifest["selected_policy"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Execution Provenance</div>'
            f"<ul style='font-size:0.86rem;line-height:1.55;margin:0;padding-left:1.2rem;'>"
            f"<li><strong>Git Commit:</strong> <code>{meta.get('git_commit')}</code> (<code>dirty={meta.get('git_dirty')}</code>)</li>"
            f"<li><strong>Source Version:</strong> <code>{meta.get('build_source_version')}</code></li>"
            f"<li><strong>Hardware:</strong> {meta['hardware']['gpu_name']} ({meta['hardware']['gpu_vram_total_gb']} GB VRAM), PyTorch <code>{meta['hardware']['torch_version']}</code></li>"
            f"<li><strong>Generator:</strong> <code>{meta['generator_model']}</code> (FP16, <code>temp=0.0</code>, <code>max_tokens=256</code>, <code>seed={meta['seed']}</code>)</li>"
            f"<li><strong>NLI Verifier:</strong> <code>{meta['nli_model']}</code></li>"
            f"<li><strong>Resume Check:</strong> <code>idempotent={res['resume_idempotent']}</code> (skipped={res['skipped_existing']}, dups={res['duplicate_keys_detected']})</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Frozen Phase 5E Uncertainty Policy</div>'
            f"<ul style='font-size:0.86rem;line-height:1.55;margin:0;padding-left:1.2rem;'>"
            f"<li><strong>Conflict Aggregation:</strong> <code>{pol['conflict_aggregation']}</code> (bidirectional raw NLI)</li>"
            f"<li><strong>Aggregation Family:</strong> <code>{pol['aggregation_family']}</code> (override=<code>{pol['conflict_override_threshold']}</code>, floor=<code>{pol['conflict_override_floor']}</code>)</li>"
            f"<li><strong>Weights (sum=1.00):</strong> <code>{pol['weights']}</code></li>"
            f"<li><strong>Calibration:</strong> <code>{pol['calibration_method']}</code> · abstain=<code>{pol['calibrated_abstain_threshold']}</code> · caution=<code>{pol['caution_threshold']}</code></li>"
            f"<li><strong>Per-Ablation T:</strong> <code>{meta['per_config_temperatures']}</code></li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )

    st.subheader("Live SHA-256 Artifact Verification")
    st.dataframe(pd.DataFrame(verify_artifact_integrity()), use_container_width=True, hide_index=True)

    st.subheader("Track Separation: Retrieval (Phase 3D) vs. Controlled Generation (Phase 7)")
    if data.dev_retrieval_summary:
        ret_m = data.dev_retrieval_summary.get("methods", {})
        ret_rows = [
            {
                "Retrieval Method (Dev Only, 16q / 96 unique chunks)": name,
                "MRR": vals.get("mrr"),
                "Recall@1": (vals.get("metrics_at_k") or {}).get("1", {}).get("recall@1"),
                "Recall@3": (vals.get("metrics_at_k") or {}).get("3", {}).get("recall@3"),
                "Warm Mean ms": (vals.get("latency") or {}).get("mean_ms"),
            }
            for name, vals in ret_m.items()
        ]
        if ret_rows:
            st.dataframe(pd.DataFrame(ret_rows), use_container_width=True, hide_index=True)
    st.caption("End-to-end adaptive retrieval is strictly separated from the controlled fixed-context C1–C6 generation ablations above.")

    st.subheader("Explicit Disclosures & Related Work")
    st.markdown(
        "- **Non-novelty disclosure:** TrustRAG evaluates existing verification, NLI, contradiction, hybrid retrieval, and abstention mechanisms under controlled evidence conditions — it does not claim them as novel inventions.\n"
        "- **Benchmark & annotation limits:** Synthetic curated 50-question paired benchmark (`paired_test_200_v1_2_frozen.jsonl`). All reference checks, rubric labels, and failure diagnostics are AI-assisted (`human_verified=false`, `confirmatory=false`).\n"
        "- **Related work:** Setiawan (2026), *arXiv:2608.22228* (GRAB-RAG); Chen, Hua, & Xiao (2026), *arXiv:2609.37469* (RINSE)."
    )

    st.download_button(
        "Download Frozen Policy Manifest (JSON)",
        json.dumps(data.frozen_manifest, indent=2).encode("utf-8"),
        "phase5e_frozen_exploratory_policy.json",
        "application/json",
    )
