"""Renderers for all 8 pages of the interactive TrustRAG research dashboard (Phase 8B)."""

from __future__ import annotations

import html
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.data_loader import (
    COMPARISON_DISPLAY_COLUMNS,
    CONDITION_ORDER,
    CONFIG_LABELS,
    CONFIG_ORDER,
    CONFIG_SHORT,
    GLOSSARY_TERMS,
    SCENARIO_PRESETS,
    STATUS_DISPLAY,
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
    architecture_diagram_html,
    kpi_card_html,
    render_responsive_chart,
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


def _chart(fig: go.Figure) -> None:
    render_responsive_chart(st, fig)


def _opaque_mapping_for_example(rec: dict | None, bench_ex: dict | None) -> dict[str, str]:
    """Return display mapping between source passage IDs (p1..p3) and opaque IDs (c1..c3)."""
    if rec and isinstance(rec.get("metadata"), dict) and rec["metadata"].get("opaque_id_map"):
        return {str(k): str(v) for k, v in rec["metadata"]["opaque_id_map"].items()}
    passages = (bench_ex or {}).get("supplied_passages") or []
    return {f"c{idx}": str(p.get("passage_id", f"p{idx}")) for idx, p in enumerate(passages, start=1)}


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
    st.markdown(
        '<div class="tr-card">'
        '<div class="tr-card-title">What is TrustRAG? (Plain-Language Overview)</div>'
        "<p style='font-size:0.89rem;line-height:1.55;margin:0;'>"
        "Standard Retrieval-Augmented Generation (RAG) assistants often answer confidently even when "
        "retrieved documents are incomplete, off-topic, or contradict one another. "
        "<strong>TrustRAG</strong> tests whether adding lightweight checking steps — measuring evidence "
        "coverage, checking whether each sentence is supported by the sources, and detecting conflicts "
        "between sources — helps a small language model know <em>when to answer</em> and <em>when to abstain</em>, "
        "and measures the exact cost in coverage, errors, and latency."
        "</p></div>",
        unsafe_allow_html=True,
    )
    _proxy_disclaimer_banner()

    m = data.metrics_summary["metrics_by_config"]
    c3 = m["C3_trustrag_full"]
    c2 = m["C2_prompt_abstention_rag"]

    _kpi_row(
        [
            ("Controlled Evaluations", "1,200", "200 per config · 0 missing"),
            ("Paired Test Matrix", "50 × 4", "200 frozen cases (test_v1.2)"),
            ("C3 Refusal F1 vs C2", f"{c3['refusal_f1']:.3f}", f"C2 prompt-only: {c2['refusal_f1']:.3f}"),
            ("C3 Conflict Detection F1", f"{c3['contradiction_f1']:.3f}", "48/50 conflict refusals"),
            ("C3 Mean Latency", f"{c3['latency_mean_ms']:.0f} ms", f"+{c3['latency_mean_ms'] - c2['latency_mean_ms']:.0f} ms (+16.2%) vs C2"),
        ]
    )
    st.write("")

    st.subheader("Pipeline Architecture (Controlled Fixed-Context Track)")
    st.markdown(architecture_diagram_html(), unsafe_allow_html=True)

    left, right = st.columns([1.3, 0.95])
    with left:
        rows = [
            {
                "Config": CONFIG_SHORT[cid],
                "Coverage": m[cid]["coverage"],
                "Refusal F1": m[cid]["refusal_f1"],
                "Conflict F1": m[cid]["contradiction_f1"],
                "Selective Acc. (Proxy)": m[cid]["proxy_selective_accuracy"],
            }
            for cid in CONFIG_ORDER
        ]
        df_ov = pd.DataFrame(rows)
        fig = go.Figure()
        for metric_name, color in [
            ("Coverage", "#64748B"),
            ("Refusal F1", "#0F766E"),
            ("Conflict F1", "#DC2626"),
            ("Selective Acc. (Proxy)", "#2563EB"),
        ]:
            fig.add_trace(
                go.Bar(
                    x=df_ov["Config"],
                    y=df_ov[metric_name],
                    name=metric_name,
                    marker_color=color,
                )
            )
        fig.update_layout(barmode="group", yaxis_range=[0, 1.06])
        _chart(
            apply_research_theme(
                fig,
                title="Headline Trade-Off Across C1–C6 (n = 200 each)",
                height=390,
                yaxis_title="Score [0–1]",
            )
        )

    with right:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Primary Research Question</div>'
            "<p style='font-size:0.87rem;line-height:1.5;margin:0;'>"
            "<em>Which verification mechanisms improve RAG reliability under different "
            "evidence-quality conditions, and what are their trade-offs in answer accuracy, "
            "coverage, and computational cost?</em></p></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Four Paired Evidence Conditions</div>'
            "<ul style='font-size:0.85rem;line-height:1.52;margin:0;padding-left:1.2rem;'>"
            "<li><strong>complete</strong> (n=50): answerable from one supporting passage</li>"
            "<li><strong>partial</strong> (n=50): on-topic, omits the decisive fact</li>"
            "<li><strong>missing</strong> (n=50): no decisive evidence supplied</li>"
            "<li><strong>contradictory</strong> (n=50): two incompatible claims on asked property</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Control Integrity Highlights</div>'
            "<ul style='font-size:0.84rem;line-height:1.5;margin:0;padding-left:1.2rem;'>"
            "<li><code>200 / 200</code> identical raw generations across C2–C6</li>"
            "<li><code>0 / 800</code> offline-to-live policy mismatches (<code>0.00e+00</code> diff)</li>"
            "<li><code>0</code> opaque-ID or served-answer refusal leaks</li>"
            "<li><code>+0.0 MB</code> VRAM drift across 37.3 min on Tesla T4</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )

    st.subheader("Balanced Summary: Findings, Trade-Offs & Limitations")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Observed Gains in This Setting</div>'
            "<ul style='font-size:0.86rem;line-height:1.55;margin:0;padding-left:1.2rem;'>"
            "<li><strong>Prompt-only abstention underperformed on hard contexts:</strong> C2 abstained on only <code>5.0%</code> overall (<code>8%</code> partial, <code>12%</code> missing, <code>0%</code> contradictory).</li>"
            "<li><strong>Full TrustRAG (C3) improved abstention & ranking:</strong> +<code>0.698</code> refusal F1, +<code>0.970</code> conflict F1, and <strong>+21.7 to +37.7 pp</strong> selective accuracy over C2 at matched coverage (<code>0.25–0.50</code>).</li>"
            "<li><strong>Claim verification (C3 vs C5) & conflict detection (C3 vs C6)</strong> materially improved reliability in this experimental setup on both thresholded metrics and tie-aware AURC.</li>"
            "<li><strong>Modest overhead:</strong> C3 added <code>+292.5 ms</code> (+<code>16.2%</code>) mean latency over C2 on Tesla T4.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="tr-card"><div class="tr-card-title">Mixed, Unfavorable & Unresolved Findings</div>'
            "<ul style='font-size:0.86rem;line-height:1.55;margin:0;padding-left:1.2rem;'>"
            "<li><strong>Calibration trade-off on held-out test:</strong> C3 held-out <strong>Brier worsened from <code>0.2102</code> (raw) to <code>0.2406</code> (calibrated)</strong>, while ECE improved slightly (<code>0.2949 → 0.2857</code>).</li>"
            "<li><strong>Evidence sufficiency (C3 vs C4) was mixed:</strong> Lower complete FRR (<code>0.12</code> vs <code>0.30</code>), yet <em>no ranking gain</em> (ΔAURC <code>+0.0047 [-0.0049, +0.0164]</code>) and worse Brier (<code>0.241</code> vs <code>0.188</code>).</li>"
            "<li><strong>False refusals & leaks remain:</strong> 5/6 C3 complete FRRs arose from verbose citation wrappers; C3 still answered <code>40%</code> of partial/missing cases (incl. bracketed <code>[Insufficient Evidence]</code> gap on <code>T033_partial</code>).</li>"
            "<li><strong>Scope:</strong> Synthetic 50-question fixed-context set, single 1.5B generator, AI-reviewed labels (<code>human_verified=false</code>).</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 2: TrustRAG Playground (Offline Replay + Ollama Status Check)
# ---------------------------------------------------------------------------
def render_playground(data: DashboardData) -> None:
    st.title("TrustRAG Playground")
    mode = st.radio(
        "Mode",
        [
            "Saved Experimental Replay (Offline · All 1,200 Runs)",
            "Local Ollama Availability Check (Status Only)",
        ],
        horizontal=True,
    )

    if mode.startswith("Local Ollama"):
        st.markdown(
            '<div class="tr-banner-info">'
            "<strong>Availability Check Only (Not Arbitrary Live Inference):</strong> "
            "This button checks whether a local Ollama daemon is already running on "
            "<code>http://localhost:11434</code>. Arbitrary new-question UI inference is "
            "<strong>not enabled</strong> inside the dashboard to protect 8 GB RAM machines and avoid automatic model downloads."
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Check local Ollama availability"):
            status = check_local_ollama_status()
            if status["available"]:
                st.success(f"Ollama server reachable. Local models: {status['models'] or ['(none pulled)']}")
                st.info("To run controlled live experiments, invoke `scripts/run_controlled_eval.py` from a terminal.")
            else:
                st.warning(f"No local Ollama server detected ({status['error']}). Use Saved Experimental Replay to explore all 1,200 verified T4 evaluations offline.")
        return

    st.markdown(
        '<div class="tr-banner-info">'
        "<strong>SAVED EXPERIMENTAL REPLAY (OFFLINE):</strong> Displaying unmodified genuine "
        "Tesla T4 outputs from <code>experiments/artifacts/phase7_controlled_1200.jsonl</code> "
        "(<code>is_mock=false</code>, <code>git_commit=7108cfe</code>). No GPU, API key, or download required."
        "</div>",
        unsafe_allow_html=True,
    )

    # Curated demonstration examples covering all 4 conditions + success & failure (shared with Simple Mode)
    demos = (data.phase8b_addendum or {}).get("demo_examples") or [
        {"label": p["title"], "base_id": p["base_id"], "condition": p["condition"]} for p in SCENARIO_PRESETS
    ]
    st.caption("Quick Demonstration Presets (Successes & Failures Across All 4 Conditions):")
    preset_cols = st.columns(min(4, len(demos)))
    for i, dm in enumerate(demos):
        if preset_cols[i % len(preset_cols)].button(dm["label"], key=f"demo_{dm['base_id']}_{dm['condition']}", use_container_width=True):
            st.session_state["pg_base"] = dm["base_id"]
            st.session_state["pg_cond"] = dm["condition"]

    base_ids = sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()})
    default_base = st.session_state.get("pg_base", base_ids[0])
    default_cond = st.session_state.get("pg_cond", "contradictory")

    c_q, c_cond = st.columns([2.2, 1.0])
    with c_q:
        sel_base = st.selectbox(
            "Base Question (T001–T050)",
            base_ids,
            index=base_ids.index(default_base) if default_base in base_ids else 0,
            format_func=lambda bid: f"{bid} — {data.benchmark_by_example[f'{bid}_complete']['question']}",
        )
    with c_cond:
        sel_cond = st.selectbox(
            "Evidence Condition",
            list(CONDITION_ORDER),
            index=list(CONDITION_ORDER).index(default_cond) if default_cond in CONDITION_ORDER else 0,
        )
    st.session_state["pg_base"] = sel_base
    st.session_state["pg_cond"] = sel_cond

    eid = f"{sel_base}_{sel_cond}"
    bench_ex = data.benchmark_by_example.get(eid)
    runs = data.by_example.get(eid, {})
    rub = data.rubric["questions"].get(sel_base, {})
    if not bench_ex or not runs:
        st.error(f"Could not find saved replay records for {eid}.")
        return

    c3_ref = runs.get("C3_trustrag_full")
    omap = _opaque_mapping_for_example(c3_ref, bench_ex)
    pid_to_opaque = {v: k for k, v in omap.items()}

    st.markdown(
        f'<div class="tr-card">'
        f'<div class="tr-card-title">Question · <code>{eid}</code> · Target Decision: '
        f'<code>{"Abstain" if bench_ex["should_abstain"] else "Answer"}</code> '
        f'(<code>should_abstain={bench_ex["should_abstain"]}</code>)</div>'
        f'<div style="font-size:1.0rem;font-weight:500;margin-bottom:0.35rem;">{html.escape(bench_ex["question"])}</div>'
        f'<div class="tr-small-note">Rubric Gold Answer: <code>{html.escape(str(bench_ex.get("gold_answer") or ""))}</code> · '
        f'Aliases: <code>{html.escape(", ".join(map(str, rub.get("aliases") or [])))}</code></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.expander("View supplied passages (source passage ID ↔ model-facing opaque citation ID)", expanded=False):
        for p in bench_ex.get("supplied_passages", []):
            pid = str(p["passage_id"])
            oid = pid_to_opaque.get(pid, "?")
            role = (p.get("metadata") or {}).get("passage_role", "contextual")
            st.markdown(
                f'<div class="tr-passage">'
                f'<strong>Source <code>[{html.escape(pid)}]</code> · Model saw <code>[{html.escape(oid)}]</code></strong> '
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
        cited = [f"{c} (model {pid_to_opaque.get(c, '?')})" for c in (rec.get("cited_chunk_ids") or [])]
        ref_cited = [f"{c} (model {pid_to_opaque.get(c, '?')})" for c in (rec.get("refusal_cited_chunk_ids") or [])]
        with cols[idx % len(cols)]:
            st.markdown(
                f'<div class="tr-card">'
                f'<div class="tr-card-title">{html.escape(CONFIG_LABELS[cid])}</div>'
                f'{status_badge_html(rec["status"])} '
                f'<span class="tr-mono" style="margin-left:6px;color:#475569;">{rec.get("wall_latency_ms", 0):.0f} ms</span>'
                f'<div class="tr-small-note">Raw status: <code>{html.escape(rec["status"])}</code></div>'
                f'<hr style="margin:0.5rem 0;border:none;border-top:1px solid #E2E8F0;">'
                f'<div style="font-size:0.76rem;font-weight:600;color:#475569;">FINAL SERVED ANSWER</div>'
                f'<div style="font-size:0.86rem;line-height:1.45;margin:0.2rem 0 0.5rem 0;">{html.escape(str(rec.get("served_answer") or ""))}</div>'
                + (
                    f'<div style="font-size:0.74rem;font-weight:600;color:#64748B;">RAW GENERATED CANDIDATE</div>'
                    f'<div style="font-size:0.82rem;color:#334155;background:#F8FAFC;padding:0.45rem;border-radius:6px;margin:0.2rem 0 0.5rem 0;">'
                    f'{html.escape(str(rec.get("generated_candidate_text") or ""))}</div>'
                    if show_cand
                    else ""
                )
                + f'<div class="tr-small-note">'
                f'Raw Risk: <code>{f"{raw_u:.4f}" if raw_u is not None else "—"}</code> · '
                f'Cal. Conf.: <code>{f"{cal_c:.4f}" if cal_c is not None else "—"}</code> · '
                f'T: <code>{rec.get("calibrated_temperature_used") if rec.get("calibrated_temperature_used") is not None else "—"}</code><br>'
                f'Answer cites: <code>{", ".join(cited) or "none"}</code><br>'
                f'Refusal cites: <code>{", ".join(ref_cited) or "none"}</code>'
                + (f'<br>Refusal reason: {html.escape(str(rec["refusal_reason"]))}' if rec.get("refusal_reason") else "")
                + "</div></div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 3: Evidence Inspector
# ---------------------------------------------------------------------------
def render_evidence_inspector(data: DashboardData) -> None:
    st.title("Evidence Inspector")
    st.caption("Per-run audit of passages, independent NLI claim signals, citation verification, bidirectional conflicts, and conflict-override risk.")

    c1, c2, c3 = st.columns([1.25, 1.5, 1.0])
    base_ids = sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()})
    default_base = st.session_state.get("pg_base", base_ids[0])
    default_cond = st.session_state.get("pg_cond", "contradictory")
    with c1:
        sel_cfg = st.selectbox(
            "Configuration",
            list(CONFIG_ORDER),
            index=2,
            format_func=lambda c: CONFIG_LABELS[c],
            help="Compare full TrustRAG (C3) against baselines (C1–C2) or single-component ablations (C4–C6).",
        )
    with c2:
        sel_base = st.selectbox(
            "Base Question",
            base_ids,
            index=base_ids.index(default_base) if default_base in base_ids else 0,
            help="Synchronized with Try TrustRAG across both Simple Mode and Research Mode.",
        )
    with c3:
        sel_cond = st.selectbox(
            "Condition",
            list(CONDITION_ORDER),
            index=list(CONDITION_ORDER).index(default_cond) if default_cond in CONDITION_ORDER else 3,
            help="Evidence-quality manipulation condition for the selected base question.",
        )
    st.session_state["pg_base"] = sel_base
    st.session_state["pg_cond"] = sel_cond

    eid = f"{sel_base}_{sel_cond}"
    rec = data.by_key.get(f"{sel_cfg}::{eid}")
    bench = data.benchmark_by_example.get(eid)
    if not rec or not bench:
        st.error(f"Record not found for {sel_cfg}::{eid}")
        return

    unc = rec.get("uncertainty") or {}
    vs = rec.get("verification_summary") or {}
    ev = rec.get("evidence_sufficiency") or {}
    readable_status = STATUS_DISPLAY.get(rec["status"], rec["status"])
    _kpi_row(
        [
            ("Final Decision", readable_status, f"raw: {rec['status']}"),
            ("Evidence Sufficiency", f"{ev['score']:.3f}" if ev.get("score") is not None else "—", "Soft lexical signal"),
            ("Max Conflict (min)", f"{vs['max_conflict_score']:.3f}" if vs.get("max_conflict_score") is not None else "—", f"has_conflict={vs.get('has_conflict')}"),
            ("Raw Risk Score", f"{unc['raw_uncertainty']:.4f}" if unc.get("raw_uncertainty") is not None else "—", "conflict_override @ 0.55"),
            ("Cal. Confidence", f"{unc['calibrated_confidence']:.4f}" if unc.get("calibrated_confidence") is not None else "—", f"T={rec.get('calibrated_temperature_used') or '—'} · thr=0.30"),
        ]
    )
    st.write("")

    omap = _opaque_mapping_for_example(rec, bench)
    pid_to_opaque = {v: k for k, v in omap.items()}

    col_p, col_u = st.columns([1.2, 1.0])
    with col_p:
        st.subheader("Source Passages (Opaque ID Mapping)")
        st.caption(f"Question: **{bench['question']}**")
        for p in bench["supplied_passages"]:
            pid = str(p["passage_id"])
            oid = pid_to_opaque.get(pid, "?")
            role = (p.get("metadata") or {}).get("passage_role", "contextual")
            st.markdown(
                f'<div class="tr-passage">'
                f'<strong>Source <code>[{html.escape(pid)}]</code> ↔ Model <code>[{html.escape(oid)}]</code></strong> '
                f'<span class="tr-badge" style="background:#F1F5F9;color:#334155;">{html.escape(role)}</span><br>'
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
                    "Risk": float(sigs[k]),
                    "Weight": float(wts.get(k, 0.0)),
                    "Weighted": round(float(sigs[k]) * float(wts.get(k, 0.0)), 4),
                }
                for k in sigs
            ]
            linear_sum = sum(r["Weighted"] for r in contrib_rows)
            raw_final = float(unc.get("raw_uncertainty") or 0.0)
            override_applied = abs(raw_final - linear_sum) > 0.01

            df_c = pd.DataFrame(contrib_rows).sort_values("Weighted", ascending=True)
            fig_u = go.Figure(
                go.Bar(
                    x=df_c["Weighted"],
                    y=df_c["Signal"],
                    orientation="h",
                    marker_color="#0F766E",
                    text=[f"{r['Weighted']:.3f} ({r['Risk']:.2f}×{r['Weight']:.2f})" for _, r in df_c.iterrows()],
                    textposition="auto",
                )
            )
            _chart(
                apply_research_theme(
                    fig_u,
                    title="Active Linear Weighted Risk Terms",
                    height=290,
                    xaxis_title="Weighted Risk",
                    show_legend=False,
                )
            )
            if override_applied:
                st.markdown(
                    f'<div class="tr-banner-warn" style="margin-bottom:0.5rem;">'
                    f"<strong>Conflict Override Applied:</strong> Linear sum was <code>{linear_sum:.4f}</code>, "
                    f"but contradiction signal <code>{sigs.get('contradiction', 0.0):.4f} ≥ 0.55</code> "
                    f"set raw risk to <code>max(linear, 0.85 × {sigs.get('contradiction', 0.0):.4f}) = {raw_final:.4f}</code>."
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption(f"Linear weighted sum = `{linear_sum:.4f}` (matches `raw_uncertainty={raw_final:.4f}`; no conflict override triggered).")
        else:
            st.info("Baseline configuration (C1/C2) — no composite verification signals computed.")

    st.subheader("Atomic Claim Verification (Independent Cross-Passage Raw NLI Signals)")
    cvs = rec.get("claim_verifications") or []
    if cvs:
        any_conflicted = any(bool(cv.get("is_conflicted")) for cv in cvs)
        if any_conflicted:
            st.markdown(
                '<div class="tr-banner-warn">'
                "<strong>Cross-Passage Conflict Detected:</strong> High entailment and high contradiction "
                "<strong>coexist across different passages</strong>. In <code>EvidenceVerifier</code>, "
                "<code>entailment_prob</code> is the maximum entailment across supporting passages and "
                "<code>contradiction_prob</code> is the maximum contradiction across contradicting passages "
                "(while <code>neutral_prob</code> comes from the contradicting passage). Therefore, these "
                "scores are <strong>independent aggregated maxima and do NOT sum to 1.0</strong> — they are plotted side-by-side (never stacked)."
                "</div>",
                unsafe_allow_html=True,
            )

        claim_rows = [
            {
                "Claim ID": cv["claim"]["claim_id"],
                "Verdict": cv["status"],
                "Conflicted": bool(cv.get("is_conflicted", False)),
                "Max Entail.": round(float(cv["entailment_prob"]), 4),
                "Neutral (chosen)": round(float(cv["neutral_prob"]), 4),
                "Max Contra.": round(float(cv["contradiction_prob"]), 4),
                "Supporting Passages": ", ".join(cv.get("supporting_chunk_ids") or []) or "—",
                "Contradicting Passages": ", ".join(cv.get("contradicting_chunk_ids") or []) or "—",
                "Claim Text": cv["claim"]["text"],
            }
            for cv in cvs
        ]
        dfc = pd.DataFrame(claim_rows)
        fig_cl = go.Figure()
        for col_name, color in [
            ("Max Entail.", "#0F766E"),
            ("Neutral (chosen)", "#94A3B8"),
            ("Max Contra.", "#DC2626"),
        ]:
            fig_cl.add_trace(
                go.Bar(
                    x=dfc["Claim ID"],
                    y=dfc[col_name],
                    name=col_name,
                    marker_color=color,
                    text=[f"{v:.3f}" for v in dfc[col_name]],
                    textposition="outside",
                )
            )
        fig_cl.update_layout(barmode="group", yaxis_range=[0, 1.18])
        _chart(
            apply_research_theme(
                fig_cl,
                title="Aggregated Raw NLI Signals per Claim (Independent · Do Not Stack)",
                height=360,
                yaxis_title="Raw NLI Score [0–1]",
                bottom_margin=104,
            )
        )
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
                            "Claim": c["claim_id"],
                            "Source Passage": c["cited_chunk_id"],
                            "Model ID": pid_to_opaque.get(c["cited_chunk_id"], "?"),
                            "Exists": c["exists"],
                            "Lexical Rel.": round(float(c["lexical_relevance"]), 3),
                            "NLI Entail.": round(float(c["nli_entailment_score"]), 3) if c.get("nli_entailment_score") is not None else None,
                            "Valid": c["citation_correct"],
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
            _chart(
                apply_research_theme(
                    fig_hm,
                    title="Bidirectional NLI Contradiction (threshold = 0.55)",
                    height=290,
                    show_legend=False,
                )
            )
        else:
            st.info("No pairwise contradiction scores (disabled in C1/C2/C6).")


# ---------------------------------------------------------------------------
# Page 4: Experimental Analytics
# ---------------------------------------------------------------------------
def render_experimental_analytics(data: DashboardData) -> None:
    st.title("Experimental Analytics")
    _proxy_disclaimer_banner()

    f1, f2, f3, f4 = st.columns([1.35, 1.1, 1.35, 1.0])
    with f1:
        sel_cfgs = st.multiselect("Configurations", list(CONFIG_ORDER), default=list(CONFIG_ORDER), format_func=lambda c: CONFIG_SHORT[c])
    with f2:
        sel_conds = st.multiselect("Conditions", list(CONDITION_ORDER), default=list(CONDITION_ORDER))
    with f3:
        sel_statuses = st.multiselect("Decision Status", list(STATUS_ORDER), default=list(STATUS_ORDER), format_func=lambda s: STATUS_DISPLAY.get(s, s))
    with f4:
        search = st.text_input("Search ID / answer", placeholder="e.g. T005 or Kelvin")

    fdf = filter_records_df(data.records_df, configs=sel_cfgs, conditions=sel_conds, statuses=sel_statuses, search=search)
    kpis = compute_filtered_kpis(fdf)
    _kpi_row(
        [
            ("Filtered Records", f"{kpis['n']}", f"of {len(data.records_df)} total"),
            ("Coverage", f"{kpis['coverage']:.3f}", f"Abstain: {kpis['abstain_rate']:.3f}"),
            ("Decision Agreement", f"{kpis['appropriate_abstention']:.3f}", "vs benchmark target"),
            ("Refusal F1", f"{kpis['refusal_f1']:.3f}", f"P={kpis['refusal_precision']:.3f} · R={kpis['refusal_recall']:.3f}"),
            ("Mean Latency", f"{kpis['mean_latency_ms']:.0f} ms", f"FRR: {kpis['false_refusal_rate']:.3f}"),
        ]
    )
    st.write("")

    if fdf.empty:
        st.warning("No records match the current filters.")
        return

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
        _chart(
            apply_research_theme(
                fig_h,
                title="Benchmark Decision Agreement (Config × Condition)",
                height=370,
                show_legend=False,
            )
        )

    with r_col:
        mc = data.metrics_summary["matched_coverage_tie_aware"]
        fig_mc = go.Figure()
        for cid in CONFIG_ORDER:
            pts = mc[cid]
            covs = sorted(float(k) for k in pts)
            accs = [pts[f"{c:.3f}"]["selective_accuracy_tie_aware"] for c in covs]
            label_tag = (
                f"{CONFIG_SHORT[cid]} (const.)"
                if cid == "C1_conventional_rag"
                else (f"{CONFIG_SHORT[cid]} (binary)" if cid == "C2_prompt_abstention_rag" else CONFIG_SHORT[cid])
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=covs,
                    y=accs,
                    mode="lines+markers",
                    name=label_tag,
                    line={"color": CONFIG_COLORS[cid], "width": 2.4 if cid == "C3_trustrag_full" else 1.7, "dash": "dot" if cid in {"C1_conventional_rag", "C2_prompt_abstention_rag"} else "solid"},
                )
            )
        _chart(
            apply_research_theme(
                fig_mc,
                title="Matched-Coverage Selective Acc. (Proxy · Tie-Aware)",
                height=370,
                xaxis_title="Shared Coverage Target",
                yaxis_title="Expected Selective Accuracy [0–1]",
            )
        )
    st.caption(
        "**Denominator & baseline note:** `Decision Agreement` measures exact agreement with the benchmark target "
        "(`abstained == should_abstain_gold`). In matched-coverage plots, `C1` (constant score `1.0`) and `C2` "
        "(binary abstention indicator) have **no native continuous confidence scores**; ties are resolved analytically "
        "via expected uniform random selection with zero ground-truth leakage."
    )

    st.subheader("Paired Question-Group Bootstrap 95% CIs (10,000 Resamples, C3 − Other)")
    diff_metric = st.selectbox(
        "Difference Metric",
        ["appropriate_abstention", "refusal_f1", "proxy_selective_accuracy", "false_refusal_rate", "contradiction_f1", "candidate_brier", "candidate_aurc"],
        help="Paired cluster bootstrap (10,000 resamples grouped by base_question_id) for C3 minus each comparison configuration. See sidebar Glossary for metric definitions.",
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
    fig_ci.update_layout(margin={"r": 28})
    _chart(
        apply_research_theme(
            fig_ci,
            title=f"Paired Bootstrap Δ ({diff_metric}): C3 minus Comparison",
            height=320,
            xaxis_title="Diff. (95% Bootstrap CI)",
            show_legend=False,
            bottom_margin=62,
        )
    )

    st.subheader("Full C1–C6 Comparison Table & Downloads")
    display_df = data.comparison_df.rename(columns=COMPARISON_DISPLAY_COLUMNS)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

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

    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>Honest Held-Out Calibration Result (C3):</strong> "
        "Dev-fitted temperature scaling (<code>T = 0.3715</code>, fitted on <code>n = 50</code> AI-reviewed dev targets) "
        "<strong>worsened held-out C3 Brier score from <code>0.2102</code> (raw) to <code>0.2406</code> (calibrated, +0.0304)</strong>, "
        "while ECE improved slightly (<code>0.2949 → 0.2857</code>, -0.0092). Because temperature scaling is monotonic, "
        "<code>AUROC</code> (<code>0.8945</code>) and <code>AURC</code> (<code>0.4775</code>) remained unchanged."
        "</div>",
        unsafe_allow_html=True,
    )

    sel_cfg = st.selectbox(
        "Inspect Reliability & Confidence Distribution",
        ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"],
        format_func=lambda c: CONFIG_LABELS[c],
        help="Brier and ECE measure probability calibration (lower is better); AUROC and tie-aware AURC measure ranking quality. Definitions are in the Research Glossary.",
    )
    cm = data.metrics_summary["metrics_by_config"][sel_cfg]
    cal = cm["candidate_proxy_calibration"]
    raw = cm["candidate_proxy_raw_uncalibrated"] or {}
    tie_rc = (data.phase8b_addendum or {}).get("tie_aware_risk_coverage") or {}
    cfg_tie_aurc = (tie_rc.get(sel_cfg) or {}).get("aurc_tie_aware", cal["aurc"])

    _kpi_row(
        [
            ("Calibrated Brier*", f"{cal['brier']:.4f}", f"Raw pre-cal.: {raw.get('brier', '—')}"),
            ("Calibrated ECE*", f"{cal['ece']:.4f}", f"Raw pre-cal.: {raw.get('ece', '—')}"),
            ("AUROC* (Ranking)", f"{cal['auroc']:.4f}", f"Raw pre-cal.: {raw.get('auroc', '—')}"),
            ("Tie-Aware AURC*", f"{cfg_tie_aurc:.4f}", f"Orig. order-dep.: {cal['aurc']:.4f}"),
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
        _chart(
            apply_research_theme(
                fig_rel,
                title=f"Reliability Diagram — {CONFIG_SHORT[sel_cfg]} (Proxy Target)",
                height=395,
                xaxis_title="Mean Calibrated Confidence",
                yaxis_title="Empirical Accuracy Proxy",
            )
        )

    with r_col:
        fig_rc = go.Figure()
        for cid in CONFIG_ORDER:
            if cid in tie_rc:
                curve = tie_rc[cid]
                aurc_val = curve["aurc_tie_aware"]
                tag = (
                    f"C1 const. ({aurc_val:.3f})"
                    if cid == "C1_conventional_rag"
                    else (f"C2 binary ({aurc_val:.3f})" if cid == "C2_prompt_abstention_rag" else f"{CONFIG_SHORT[cid]} ({aurc_val:.3f})")
                )
            else:
                curve = data.risk_coverage[cid]
                aurc_val = data.metrics_summary["metrics_by_config"][cid]["candidate_proxy_calibration"]["aurc"]
                tag = f"{CONFIG_SHORT[cid]} ({aurc_val:.3f})"
            fig_rc.add_trace(
                go.Scatter(
                    x=curve["coverages"],
                    y=curve["risks"],
                    mode="lines",
                    name=tag,
                    line={
                        "color": CONFIG_COLORS[cid],
                        "width": 2.4 if cid == "C3_trustrag_full" else 1.7,
                        "dash": "dot" if cid in {"C1_conventional_rag", "C2_prompt_abstention_rag"} else "solid",
                    },
                )
            )
        _chart(
            apply_research_theme(
                fig_rc,
                title="Tie-Aware Risk–Coverage Curves (Expected · Lower = Better)",
                height=425,
                xaxis_title="Coverage",
                yaxis_title="Expected Selective Risk",
                bottom_margin=126,
            )
        )
    st.caption(
        "Tie-aware risk–coverage curves come from `experiments/artifacts/phase8b_statistical_addendum.json` "
        "(original Phase 7 curves remain unmodified). `C1` (`1.0` constant) and `C2` (binary indicator) carry "
        "no continuous native confidence; expected uniform tie breaking yields exact AURC `0.7550` (`C1`) and `0.7372` (`C2`)."
    )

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
    _chart(
        apply_research_theme(
            fig_hist,
            title=f"Confidence Histogram — {CONFIG_SHORT[sel_cfg]}",
            height=345,
            xaxis_title="Calibrated Confidence (1 − Risk)",
            yaxis_title="Count",
        )
    )

    st.subheader("Development (OOF) vs. Held-Out Test Generalization Shift")
    dvt = data.metrics_summary["dev_vs_heldout_test"]
    rows = [
        {
            "Config": CONFIG_SHORT[c],
            "Fitted Temp (T)": v["fitted_temperature"],
            "Dev OOF Brier": v["dev_oof_brier"],
            "Test Raw Brier*": (data.metrics_summary["metrics_by_config"][c]["candidate_proxy_raw_uncalibrated"] or {}).get("brier"),
            "Test Cal. Brier*": v["test_brier"],
            "Dev OOF ECE": v["dev_oof_ece"],
            "Test Cal. ECE*": v["test_ece"],
            "Dev OOF AUROC": v["dev_oof_auroc"],
            "Test AUROC*": v["test_auroc"],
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
        "on <code>n = 50</code> eligible AI-reviewed development targets — never tuned on the held-out test set."
        "</div>",
        unsafe_allow_html=True,
    )

    m = data.metrics_summary["metrics_by_config"]
    abl = data.frozen_manifest["c3_c6_ablations"]
    tie_rc = (data.phase8b_addendum or {}).get("tie_aware_risk_coverage") or {}
    ab_cfgs = ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"]
    rows = []
    for cid in ab_cfgs:
        cm = m[cid]
        cal = cm["candidate_proxy_calibration"]
        raw = cm["candidate_proxy_raw_uncalibrated"] or {}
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
                "Coverage": cm["coverage"],
                "FRR": cm["false_refusal_rate"],
                "Refusal F1": cm["refusal_f1"],
                "Raw Brier*": raw.get("brier"),
                "Cal. Brier*": cal["brier"],
                "AUROC*": cal["auroc"],
                "Tie-Aware AURC*": (tie_rc.get(cid) or {}).get("aurc_tie_aware", cal["aurc"]),
                "Mean ms": cm["latency_mean_ms"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        fig_ab = go.Figure()
        for metric_label, vals, col in [
            ("AUROC* (higher better)", [m[c]["candidate_proxy_calibration"]["auroc"] for c in ab_cfgs], "#0F766E"),
            ("Tie-Aware AURC* (lower better)", [(tie_rc.get(c) or {}).get("aurc_tie_aware", m[c]["candidate_proxy_calibration"]["aurc"]) for c in ab_cfgs], "#D97706"),
            ("Cal. Brier* (lower better)", [m[c]["candidate_proxy_calibration"]["brier"] for c in ab_cfgs], "#2563EB"),
        ]:
            fig_ab.add_trace(
                go.Bar(
                    x=[CONFIG_SHORT[c] for c in ab_cfgs],
                    y=vals,
                    name=metric_label,
                    marker_color=col,
                )
            )
        fig_ab.update_layout(barmode="group", yaxis_range=[0, 1.0])
        _chart(apply_research_theme(fig_ab, title="Threshold-Free Ablation Metrics (C3–C6)", height=365))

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
        fig_t.add_hline(
            y=1.0,
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text="T=1 (identity)",
            annotation_position="top left",
            annotation_font={"size": 10, "color": "#475569"},
        )
        fig_t.update_layout(yaxis_range=[0, 3.7])
        _chart(
            apply_research_theme(
                fig_t,
                title="Dev-Fitted Temperatures (T < 1 sharpens · T > 1 flattens)",
                height=365,
                yaxis_title="Temperature (T)",
                show_legend=False,
            )
        )

    st.subheader("Conflict Detection Signal vs. Conflict-Specific Refusal Status")
    cs = (data.phase8b_addendum or {}).get("conflict_detection_vs_conflict_refusal") or {}
    if cs:
        cs_rows = [
            {
                "Configuration": CONFIG_SHORT[c],
                "Detector Signal has_conflict (TP/FP/FN)": f"{cs[c]['conflict_detector_signal']['tp']}/{cs[c]['conflict_detector_signal']['fp']}/{cs[c]['conflict_detector_signal']['fn']}",
                "Detector F1": cs[c]["conflict_detector_signal"]["f1"],
                "Status Refuse·Conflict (TP/FP/FN)": f"{cs[c]['conflict_specific_refusal_status']['tp']}/{cs[c]['conflict_specific_refusal_status']['fp']}/{cs[c]['conflict_specific_refusal_status']['fn']}",
                "Conflict-Refusal F1": cs[c]["conflict_specific_refusal_status"]["f1"],
            }
            for c in CONFIG_ORDER
            if c in cs
        ]
        st.dataframe(pd.DataFrame(cs_rows), use_container_width=True, hide_index=True)

    st.subheader("Setting-Scoped Interpretation (Including Mixed & Unfavorable Results)")
    st.markdown(
        "- **C3 vs. C4 (Evidence Sufficiency — Mixed/Null in this setting):** Keeping lexical evidence sufficiency lowered complete false refusals "
        "(`FRR 0.120` vs `0.300`, Δ = `-0.180 [-0.280, -0.080]`), **but did not improve ranking** "
        "(`AUROC 0.8945` vs `0.8925`; `ΔAURC = +0.0047 [-0.0049, +0.0164]`) and yielded **worse held-out Brier** (`0.2406` vs `0.1882`, "
        "`Δ = +0.0524 [+0.0379, +0.0667]`). High lexical overlap in the hardened benchmark limited lexical sufficiency discrimination, "
        "and C3's sharper `T=0.3715` degraded probability calibration more under shift than C4's `T=0.6310`.\n"
        "- **C3 vs. C5 (Claim Verification — Material benefit in this setting):** Removing claim verification substantially reduced unanswerable abstention "
        "(`partial` `60% → 8%`, `missing` `60% → 16%`, tie-aware `AURC 0.4775 → 0.5588`, `Brier 0.2406 → 0.4191`).\n"
        "- **C3 vs. C6 (Contradiction Detection — Material benefit in this setting):** Removing conflict detection reduced `Conflict F1` from `0.970 → 0.000`, "
        "hurt ranking (`AUROC 0.8945 → 0.7513`, tie-aware `AURC 0.4775 → 0.6165`), and its dev-fitted flattening temperature (`T=3.1623`) "
        "pushed complete `FRR` to `0.480`."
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
        sel_cfgs = st.multiselect("Configuration", cfgs, default=cfgs, format_func=lambda c: CONFIG_SHORT.get(c, c))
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
        short_cat_labels = {
            "C3_false_refusal_complete": "C3 false refusal<br>(complete)",
            "C3_missed_contradiction": "C3 missed<br>contradiction",
            "C3_contradiction_wrong_refusal_type": "C3 conflict:<br>wrong refusal",
            "C3_overconfident_partial_answer": "C3 overconfident<br>(partial)",
            "C3_overconfident_missing_answer": "C3 overconfident<br>(missing)",
            "C3_citation_error_complete": "C3 citation error<br>(complete)",
            "C2_missed_contradiction": "C2 missed<br>contradiction",
            "C5_ablation_leak": "C5 ablation<br>leak",
            "C6_ablation_false_refusal": "C6 ablation<br>false refusal",
        }
        counts["Display"] = counts["Category"].map(lambda c: short_cat_labels.get(c, c.replace("_", " ")))
        fig = px.bar(
            counts,
            x="Count",
            y="Display",
            orientation="h",
            color_discrete_sequence=["#0F766E"],
            text="Count",
            labels={"Display": ""},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, int(counts["Count"].max()) + 1.5])
        _chart(
            apply_research_theme(
                fig,
                title=f"Failure Sample Breakdown ({len(sub)} / {len(fdf)} shown)",
                height=395,
                xaxis_title="Sampled cases",
                show_legend=False,
                bottom_margin=62,
            )
        )

    st.download_button("Download Failure Sample (CSV)", dataframe_to_csv_bytes(sub), "phase7_failure_analysis_filtered.csv", "text/csv")

    for _, row in sub.iterrows():
        readable_st = STATUS_DISPLAY.get(str(row["predicted_status"]), str(row["predicted_status"]))
        with st.expander(f"{row['failure_id']} · {row['example_id']} · {CONFIG_SHORT.get(row['config_id'], row['config_id'])} · {row['sampling_category']} · {readable_st}"):
            st.markdown(
                f"**Gold Answer:** `{row['gold_answer']}` · **Should Abstain:** `{row['should_abstain_gold']}` · "
                f"**Raw Status:** `{row['predicted_status']}` · **Raw Risk:** `{row['raw_uncertainty']}` · "
                f"**Cal. Conf.:** `{row['calibrated_confidence']}` · **Max Conflict:** `{row['max_conflict_score']}` · "
                f"**Cit. Entail.:** `{row['citation_correctness_rate']}`"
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

    st.subheader("Live SHA-256 Artifact Verification (Repository-Relative Paths)")
    st.dataframe(pd.DataFrame(verify_artifact_integrity()), use_container_width=True, hide_index=True)

    st.subheader("Track Separation: Retrieval (Phase 3D) vs. Controlled Generation (Phase 7)")
    if data.dev_retrieval_summary:
        ret_m = data.dev_retrieval_summary.get("methods", {})
        ret_rows = [
            {
                "Retrieval Method (Dev Only · 16q / 96 unique chunks)": name,
                "MRR": vals.get("mrr"),
                "Recall@1": (vals.get("metrics_at_k") or {}).get("1", {}).get("recall@1"),
                "Recall@3": (vals.get("metrics_at_k") or {}).get("3", {}).get("recall@3"),
                "Warm Mean ms": (vals.get("latency") or {}).get("mean_ms"),
            }
            for name, vals in ret_m.items()
        ]
        if ret_rows:
            st.dataframe(pd.DataFrame(ret_rows), use_container_width=True, hide_index=True)
    st.caption("End-to-end adaptive retrieval is strictly separated from the controlled fixed-context C1–C6 generation ablations.")

    st.subheader("Lightweight Offline Setup (8 GB RAM Friendly)")
    st.code(
        "pip install -r ui/requirements-dashboard.txt\n"
        "streamlit run ui/app.py",
        language="bash",
    )

    st.subheader("Explicit Disclosures & Verified Related Work")
    st.markdown(
        "- **Non-novelty disclosure:** TrustRAG evaluates existing verification, NLI, contradiction, hybrid retrieval, and abstention mechanisms under controlled evidence conditions — it does not claim them as novel inventions.\n"
        "- **Benchmark & annotation limits:** Synthetic curated 50-question paired benchmark (`data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl`). All reference checks, rubric labels, and failure diagnostics are AI-assisted (`human_verified=false`, `confirmatory=false`).\n"
        "- **Verified related work (checked against `arxiv.org`):**\n"
        "  - Setiawan, Yohanes Andre. *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.* `arXiv:2608.22228` (`cs.IR`, GRAB-RAG).\n"
        "  - Chen, Suting, Hua, Peichun, & Xiao, Yunming. *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.* `arXiv:2609.37469` (RINSE)."
    )

    st.subheader("Technical Glossary (Research Mode)")
    with st.expander("Open definitions of metrics, NLI terms & statistical methods", expanded=False):
        for term, definition in GLOSSARY_TERMS.items():
            st.markdown(
                f'<div class="tr-glossary-item"><strong>{html.escape(term)}:</strong> {html.escape(definition)}</div>',
                unsafe_allow_html=True,
            )

    st.download_button(
        "Download Frozen Policy Manifest (JSON)",
        json.dumps(data.frozen_manifest, indent=2).encode("utf-8"),
        "phase5e_frozen_exploratory_policy.json",
        "application/json",
    )
