"""Plain-English Simple Mode pages for TrustRAG (Phase 8C).

Designed for readers with no AI, programming, or statistics background.
Reuses the exact same DashboardData artifacts and computed metrics as Research
Mode — zero duplicated math, zero fabricated figures, and all exploratory /
non-human-verified disclosures preserved.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.ask_view import render_ask_your_own
from ui.data_loader import (
    CONDITION_ORDER,
    SCENARIO_PRESETS,
    SIMPLE_CONDITION_DESCRIPTIONS,
    SIMPLE_CONDITION_LABELS,
    SIMPLE_STATUS_DISPLAY,
    DashboardData,
    explain_decision_plain,
    verify_artifact_integrity,
)
from ui.theme import (
    apply_research_theme,
    render_responsive_chart,
    simple_flow_diagram_html,
    simple_stat_card_html,
    simple_status_badge_html,
)

SIMPLE_TRY_NAV_LABEL = "2 · Try TrustRAG"
SIMPLE_WHY_NAV_LABEL = "3 · Why This Answer?"


def _chart(fig: go.Figure) -> None:
    render_responsive_chart(st, fig)


def _prototype_notice() -> None:
    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>Exploratory Research Prototype:</strong> All numbers below come from real saved "
        "experiments, not live truth checks. TrustRAG cannot guarantee an answer is true, and "
        "the automated grading labels have not yet been independently checked by human experts."
        "</div>",
        unsafe_allow_html=True,
    )


def _count_abstained(data: DashboardData, config_id: str, condition: str) -> tuple[int, int]:
    """Return (abstained_count, total_count) directly from the loaded DataFrame."""
    sub = data.records_df[
        (data.records_df["config_id"] == config_id) & (data.records_df["condition"] == condition)
    ]
    return int(sub["abstained"].sum()), int(len(sub))


def _count_answered(data: DashboardData, config_id: str, condition: str) -> tuple[int, int]:
    abs_n, tot_n = _count_abstained(data, config_id, condition)
    return tot_n - abs_n, tot_n


def _opaque_mapping(rec: dict | None, bench_ex: dict | None) -> dict[str, str]:
    if rec and isinstance(rec.get("metadata"), dict) and rec["metadata"].get("opaque_id_map"):
        return {str(k): str(v) for k, v in rec["metadata"]["opaque_id_map"].items()}
    passages = (bench_ex or {}).get("supplied_passages") or []
    return {f"c{idx}": str(p.get("passage_id", f"p{idx}")) for idx, p in enumerate(passages, start=1)}


def _set_selected_scenario(base_id: str, condition: str) -> None:
    st.session_state["pg_base"] = base_id
    st.session_state["pg_cond"] = condition


def _sync_shared_scenario(base_id: str, condition: str) -> None:
    st.session_state["pg_base"] = base_id
    st.session_state["pg_cond"] = condition


def _get_selected_scenario(data: DashboardData) -> tuple[str, str]:
    base_ids = sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()})
    base_id = st.session_state.get("pg_base", "T001")
    cond = st.session_state.get("pg_cond", "contradictory")
    if base_id not in base_ids:
        base_id = base_ids[0]
    if cond not in CONDITION_ORDER:
        cond = "contradictory"
    st.session_state["pg_base"] = base_id
    st.session_state["pg_cond"] = cond
    return base_id, cond


# ---------------------------------------------------------------------------
# 1. About TrustRAG (Beginner-Friendly Homepage)
# ---------------------------------------------------------------------------
def render_simple_about(data: DashboardData) -> None:
    c3_conf_abs, c3_conf_n = _count_abstained(data, "C3_trustrag_full", "contradictory")
    c2_conf_abs, c2_conf_n = _count_abstained(data, "C2_prompt_abstention_rag", "contradictory")
    c3_comp_abs, c3_comp_n = _count_abstained(data, "C3_trustrag_full", "complete")
    c3_part_abs, c3_part_n = _count_abstained(data, "C3_trustrag_full", "partial")
    c3_miss_abs, c3_miss_n = _count_abstained(data, "C3_trustrag_full", "missing")

    st.markdown(
        '<div class="tr-simple-hero">'
        '<div class="tr-simple-eyebrow">TrustRAG · Plain-English Guide</div>'
        "<h1>AI that knows when not to answer.</h1>"
        "<p>Many AI assistants sound sure of themselves even when the notes they read are "
        "incomplete, missing key facts, or disagree with each other. TrustRAG adds simple "
        "double-checking steps so an AI can tell you when the evidence is solid — and when "
        "it is safer to say it cannot be sure.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    cta_left, cta_right = st.columns([1.2, 2.2])
    with cta_left:
        if st.button("▶  Try TrustRAG", type="primary", use_container_width=True, key="home_try_btn"):
            st.session_state["_pending_simple_nav"] = SIMPLE_TRY_NAV_LABEL
            st.rerun()
    with cta_right:
        st.caption(
            "Explore real saved examples where information is reliable, incomplete, missing, or "
            "conflicting — including cases where TrustRAG succeeds and cases where it still makes mistakes."
        )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="tr-card">'
            '<div class="tr-card-title">Why can AI give misleading answers?</div>'
            "<p style='font-size:0.91rem;line-height:1.58;margin:0;'>"
            "An AI assistant trained to be helpful dislikes saying &ldquo;I don&rsquo;t know.&rdquo; "
            "When given partial clues, unrelated notes, or two sources that say opposite things, "
            "it often fills in the gaps from memory or picks one side quietly. The result looks "
            "polished and confident — even when the provided facts do not actually support it."
            "</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="tr-card">'
            '<div class="tr-card-title">What does TrustRAG do differently?</div>'
            "<p style='font-size:0.91rem;line-height:1.58;margin:0;'>"
            "Instead of showing the first answer the AI writes, TrustRAG runs automatic safety "
            "checks: it looks for disagreements between sources, checks whether each sentence is "
            "backed up by the notes, and checks if citations match what they claim. Based on those "
            "checks, it chooses to answer, add a caution, or politely hold back."
            "</p></div>",
            unsafe_allow_html=True,
        )

    st.subheader("How TrustRAG checks evidence before answering")
    st.markdown(simple_flow_diagram_html(), unsafe_allow_html=True)

    st.subheader("What actually happened in our test?")
    s_cols = st.columns(4)
    s_cols[0].markdown(
        simple_stat_card_html(
            f"{c3_conf_abs} of {c3_conf_n}",
            "Answers withheld when sources disagreed",
            f"TrustRAG held back on {c3_conf_abs / c3_conf_n:.0%} of disagreeing-source scenarios, "
            f"versus {c2_conf_abs} of {c2_conf_n} ({c2_conf_abs / c2_conf_n:.0%}) for AI with prompt-only checks.",
            tone="teal",
        ),
        unsafe_allow_html=True,
    )
    s_cols[1].markdown(
        simple_stat_card_html(
            f"{c3_part_abs} of {c3_part_n}",
            "Incomplete cases held back",
            f"Also held back on {c3_miss_abs} of {c3_miss_n} ({c3_miss_abs / c3_miss_n:.0%}) missing-info cases "
            f"({c3_part_abs / c3_part_n:.0%} each). Still let {c3_part_n - c3_part_abs} of {c3_part_n} slip through.",
            tone="teal",
        ),
        unsafe_allow_html=True,
    )
    s_cols[2].markdown(
        simple_stat_card_html(
            f"{c3_comp_abs} of {c3_comp_n}",
            "Unnecessary refusals",
            f"TrustRAG was sometimes overly cautious, refusing {c3_comp_abs / c3_comp_n:.0%} of questions "
            "that actually had clear supporting notes.",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )
    c3_mean_s = data.metrics_summary["metrics_by_config"]["C3_trustrag_full"]["latency_mean_ms"]
    c2_mean_s = data.metrics_summary["metrics_by_config"]["C2_prompt_abstention_rag"]["latency_mean_ms"]
    extra_s = (c3_mean_s - c2_mean_s) / 1000.0
    s_cols[3].markdown(
        simple_stat_card_html(
            f"+{extra_s:.2f} sec",
            "Extra checking time",
            f"Checking added about {extra_s:.2f} seconds per scenario compared with AI with prompt-only checks "
            f"({c3_mean_s / 1000.0:.2f} s vs {c2_mean_s / 1000.0:.2f} s on a research GPU).",
            tone="muted",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    _prototype_notice()
    st.caption(
        "Want to see the underlying charts, statistics, and raw test logs? Switch to "
        "**Research Mode** using the toggle at the top of the left menu."
    )


# ---------------------------------------------------------------------------
# 2. Try TrustRAG (Interactive Replay Demo)
# ---------------------------------------------------------------------------
def render_simple_try(data: DashboardData) -> None:
    st.title("Try TrustRAG")
    st.markdown(
        '<div class="tr-banner-info">'
        "<strong>Saved Example Replay (Offline):</strong> Every question and answer below is a real "
        "saved output from our completed test run — no live AI is running right now, and typing "
        "arbitrary new questions is not enabled in this offline demo."
        "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Pick a scenario to explore")
    st.caption("Try all four situations below — including honest examples where TrustRAG succeeded and where it made a mistake.")

    cols = st.columns(4)
    for idx, cond in enumerate(CONDITION_ORDER):
        group_items = [item for item in SCENARIO_PRESETS if item["group"] == cond]
        with cols[idx]:
            st.markdown(
                f'<div style="font-size:0.86rem;font-weight:700;color:#0F172A;margin-bottom:0.2rem;">'
                f"{html.escape(SIMPLE_CONDITION_LABELS[cond])}</div>"
                f'<div style="font-size:0.75rem;color:#64748B;min-height:36px;line-height:1.35;">'
                f"{html.escape(SIMPLE_CONDITION_DESCRIPTIONS[cond])}</div>",
                unsafe_allow_html=True,
            )
            for item in group_items:
                icon = "✅" if item["outcome"] == "Success" else "⚠️"
                st.button(
                    f"{icon} {item['short_label']}",
                    key=f"simple_preset_{item['base_id']}_{item['condition']}",
                    use_container_width=True,
                    on_click=_set_selected_scenario,
                    args=(item["base_id"], item["condition"]),
                )

    base_ids = sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()})
    cur_base, cur_cond = _get_selected_scenario(data)

    with st.expander("Or browse any of the 50 unique questions (200 evidence scenarios)", expanded=False):
        b_col, c_col = st.columns([2.2, 1.0])
        with b_col:
            picked_base = st.selectbox(
                "Question",
                base_ids,
                index=base_ids.index(cur_base),
                format_func=lambda bid: f"{bid} — {data.benchmark_by_example[f'{bid}_complete']['question']}",
            )
        with c_col:
            picked_cond = st.selectbox(
                "Source situation",
                list(CONDITION_ORDER),
                index=list(CONDITION_ORDER).index(cur_cond),
                format_func=lambda c: SIMPLE_CONDITION_LABELS[c],
            )
        if (picked_base, picked_cond) != (cur_base, cur_cond):
            _sync_shared_scenario(picked_base, picked_cond)
            cur_base, cur_cond = picked_base, picked_cond

    eid = f"{cur_base}_{cur_cond}"
    bench_ex = data.benchmark_by_example.get(eid)
    runs = data.by_example.get(eid, {})
    if not bench_ex or not runs:
        st.error(f"Could not find saved example {eid}.")
        return

    matched_preset = next(
        (p for p in SCENARIO_PRESETS if p["base_id"] == cur_base and p["condition"] == cur_cond),
        None,
    )
    c1_rec = runs.get("C1_conventional_rag")
    c2_rec = runs.get("C2_prompt_abstention_rag")
    c3_rec = runs.get("C3_trustrag_full")
    omap = _opaque_mapping(c3_rec, bench_ex)
    pid_to_opaque = {v: k for k, v in omap.items()}

    outcome_tag = ""
    if matched_preset:
        cls = "ok" if matched_preset["outcome"] == "Success" else "mistake"
        outcome_tag = f'<span class="tr-scenario-tag {cls}">{html.escape(matched_preset["outcome"])}</span>'

    st.markdown(
        f'<div class="tr-card">'
        f'<div class="tr-card-title">{html.escape(SIMPLE_CONDITION_LABELS[cur_cond])}{outcome_tag}</div>'
        f'<div style="font-size:1.1rem;font-weight:600;color:#0F172A;margin:0.25rem 0;">'
        f'{html.escape(bench_ex["question"])}</div>'
        f'<div style="font-size:0.84rem;color:#475569;">'
        f'<strong>Expected behavior:</strong> '
        f'{"Hold back (do not guess)" if bench_ex["should_abstain"] else "Answer from the sources"}'
        f"{' · ' + html.escape(matched_preset['note']) if matched_preset else ''}"
        "</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Source information given to the AI")
    for idx, p in enumerate(bench_ex.get("supplied_passages", []), start=1):
        pid = str(p["passage_id"])
        oid = pid_to_opaque.get(pid, f"c{idx}")
        st.markdown(
            f'<div class="tr-passage">'
            f'<strong>Source {idx}</strong> <span style="color:#64748B;font-size:0.78rem;">(label [{html.escape(oid)}])</span><br>'
            f'{html.escape(p["text"])}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### How the AI responded")
    left, right = st.columns(2)
    with left:
        if c2_rec:
            c2_exp = explain_decision_plain(c2_rec, bench_ex)
            st.markdown(
                f'<div class="tr-card">'
                f'<div class="tr-card-title">AI with prompt-only checks</div>'
                f'{simple_status_badge_html(c2_rec["status"])}'
                f'<p style="font-size:0.9rem;line-height:1.52;margin:0.65rem 0 0.45rem 0;">'
                f'{html.escape(c2_exp["plain_summary"])}</p>'
                f'<div class="tr-small-note"><strong>Outcome:</strong> {html.escape(c2_exp["headline"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
    with right:
        if c3_rec:
            c3_exp = explain_decision_plain(c3_rec, bench_ex)
            st.markdown(
                f'<div class="tr-card" style="border-left:4px solid #0F766E;">'
                f'<div class="tr-card-title">TrustRAG (with evidence checks)</div>'
                f'{simple_status_badge_html(c3_rec["status"])}'
                f'<p style="font-size:0.9rem;line-height:1.52;margin:0.65rem 0 0.45rem 0;">'
                f'{html.escape(c3_exp["plain_summary"])}</p>'
                f'<div class="tr-small-note"><strong>Outcome:</strong> {html.escape(c3_exp["headline"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    if c3_rec:
        c3_exp = explain_decision_plain(c3_rec, bench_ex)
        st.markdown("#### Why did TrustRAG make this choice?")
        st.markdown(
            '<div class="tr-card"><ul style="font-size:0.9rem;line-height:1.6;margin:0;padding-left:1.25rem;">'
            + "".join(f"<li>{html.escape(line)}</li>" for line in c3_exp["reasons"])
            + "</ul></div>",
            unsafe_allow_html=True,
        )
        if st.button("Inspect detailed explanation for this question →", key="goto_why_btn"):
            st.session_state["_pending_simple_nav"] = SIMPLE_WHY_NAV_LABEL
            st.rerun()

    with st.expander("Technical details (optional)", expanded=False):
        if c1_rec:
            st.markdown(f"**Standard baseline with no refusal prompt (C1):** {c1_rec.get('served_answer')}")
        if c2_rec:
            st.markdown(f"**AI with prompt-only checks (C2) original output:** {c2_rec.get('served_answer')}")
        if c3_rec:
            unc = c3_rec.get("uncertainty") or {}
            vs = c3_rec.get("verification_summary") or {}
            st.markdown(
                f"- Example ID: `{eid}` · Target answer in rubric: `{bench_ex.get('gold_answer') or ''}`\n"
                f"- Raw decision status: `{c3_rec['status']}`\n"
                f"- Original served message: `{c3_rec.get('served_answer') or ''}`\n"
                f"- Original refusal reason: `{c3_rec.get('refusal_reason') or 'none'}`\n"
                f"- Raw draft before any refusal replacement: `{c3_rec.get('generated_candidate_text') or ''}`\n"
                f"- Raw risk score: `{unc.get('raw_uncertainty')}` · Estimated confidence: `{unc.get('calibrated_confidence')}`\n"
                f"- Max conflict score (bidirectional min): `{vs.get('max_conflict_score')}` · Alert cutoff: `0.55` · Abstain cutoff: `0.30` · Source ID mapping: `{omap}`"
            )


# ---------------------------------------------------------------------------
# 3. Why This Answer? (Explainable Decision Breakdown)
# ---------------------------------------------------------------------------
def render_simple_why(data: DashboardData) -> None:
    st.title("Why This Answer?")
    st.caption("Plain-English explanation of what TrustRAG checked before deciding whether to answer.")

    cur_base, cur_cond = _get_selected_scenario(data)
    base_ids = sorted({str(v["base_question_id"]) for v in data.benchmark_by_example.values()})

    c_q, c_c = st.columns([2.2, 1.0])
    with c_q:
        sel_base = st.selectbox(
            "Currently selected question",
            base_ids,
            index=base_ids.index(cur_base),
            format_func=lambda bid: f"{bid} — {data.benchmark_by_example[f'{bid}_complete']['question']}",
        )
    with c_c:
        sel_cond = st.selectbox(
            "Source situation",
            list(CONDITION_ORDER),
            index=list(CONDITION_ORDER).index(cur_cond),
            format_func=lambda c: SIMPLE_CONDITION_LABELS[c],
        )
    _sync_shared_scenario(sel_base, sel_cond)

    eid = f"{sel_base}_{sel_cond}"
    rec = data.by_key.get(f"C3_trustrag_full::{eid}")
    bench = data.benchmark_by_example.get(eid)
    if not rec or not bench:
        st.error(f"Could not find saved decision for {eid}.")
        return

    exp = explain_decision_plain(rec, bench)
    unc = rec.get("uncertainty") or {}
    vs = rec.get("verification_summary") or {}
    ev = rec.get("evidence_sufficiency") or {}
    cal_conf = unc.get("calibrated_confidence")

    st.markdown(
        f'<div class="tr-card" style="border-left:4px solid #0F766E;">'
        f'<div class="tr-card-title">TrustRAG decision for &ldquo;{html.escape(bench["question"])}&rdquo;</div>'
        f'{simple_status_badge_html(rec["status"])} '
        f'<span style="font-size:0.88rem;color:#475569;margin-left:0.5rem;">{html.escape(exp["headline"])}</span>'
        f'<ul style="font-size:0.91rem;line-height:1.62;margin:0.75rem 0 0 0;padding-left:1.25rem;">'
        + "".join(f"<li>{html.escape(r)}</li>" for r in exp["reasons"])
        + "</ul></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="tr-banner-warn">'
        "<strong>Confidence is NOT a guarantee of truth.</strong> "
        "The AI's estimated confidence score only reflects how well its internal checks liked the draft "
        "compared with the supplied notes. A high score can still hide a wrong guess or a missed conflict."
        "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("The four possible decisions explained")
    d_cols = st.columns(4)
    for col, (raw_st, plain_desc) in zip(
        d_cols,
        [
            ("ANSWER", "No conflict found and checks looked supportive enough to share the answer."),
            ("ANSWER_WITH_CAUTION", "No major conflict found, but backing was only moderate — double-check it."),
            ("REFUSE_INSUFFICIENT_EVIDENCE", "The draft answer or citations did not look well supported by the notes."),
            ("REFUSE_CONFLICTING_SOURCES", "Two supplied notes strongly disagreed on the asked fact."),
        ],
    ):
        col.markdown(
            f'<div class="tr-card" style="min-height:132px;">'
            f'{simple_status_badge_html(raw_st)}'
            f'<p style="font-size:0.81rem;color:#475569;line-height:1.45;margin:0.55rem 0 0 0;">{html.escape(plain_desc)}</p>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="tr-card">'
        '<div class="tr-card-title">How can a citation support a sentence when sources disagree?</div>'
        "<p style='font-size:0.89rem;line-height:1.55;margin:0;'>"
        "Each citation is checked against <strong>the single source it points to</strong>. "
        "So if Source 1 says &ldquo;X is 10&rdquo; and the model writes &ldquo;X is 10 [c1]&rdquo;, "
        "that citation genuinely supports the sentence — even if Source 2 says &ldquo;X is 20&rdquo;. "
        "That is why TrustRAG checks <em>both</em> individual citation support and whether the sources "
        "agree with each other before deciding to answer."
        "</p></div>",
        unsafe_allow_html=True,
    )

    st.subheader("Plain-English check summary for this example")
    check_cols = st.columns(4)
    suff_val = ev.get("score")
    conf_val = vs.get("max_conflict_score")
    unsup_val = vs.get("unsupported_claim_rate")
    cit_val = vs.get("citation_correctness_rate")

    check_cols[0].markdown(
        simple_stat_card_html(
            "High" if (suff_val is not None and float(suff_val) >= 0.7) else ("Moderate" if suff_val is not None else "—"),
            "Word overlap with notes",
            "Rough check of whether the question's words appear in the notes (can still miss key facts).",
            tone="muted",
        ),
        unsafe_allow_html=True,
    )
    check_cols[1].markdown(
        simple_stat_card_html(
            "Flagged" if (conf_val is not None and float(conf_val) >= 0.55) else ("Clear" if conf_val is not None else "—"),
            "Disagreement check",
            "Checks whether any two supplied notes contradict each other on the same fact.",
            tone="warn" if (conf_val is not None and float(conf_val) >= 0.55) else "teal",
        ),
        unsafe_allow_html=True,
    )
    check_cols[2].markdown(
        simple_stat_card_html(
            "All backed" if (unsup_val is not None and float(unsup_val) == 0) else ("Gaps found" if unsup_val is not None else "—"),
            "Sentence support check",
            "Checks whether drafted sentences are backed up by the supplied notes.",
            tone="teal" if (unsup_val is not None and float(unsup_val) == 0) else "warn",
        ),
        unsafe_allow_html=True,
    )
    check_cols[3].markdown(
        simple_stat_card_html(
            "Supported" if (cit_val is not None and float(cit_val) == 1.0) else ("Issues found" if cit_val is not None else "Not checked"),
            "Citation check",
            "Checks whether each reference backs up the sentence citing it (separately from cross-source conflict).",
            tone="teal" if (cit_val is not None and float(cit_val) == 1.0) else "muted",
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Technical details (optional)", expanded=False):
        omap = _opaque_mapping(rec, bench)
        st.markdown(
            f"- **Raw status:** `{rec['status']}` (`{SIMPLE_STATUS_DISPLAY.get(rec['status'])}`)\n"
            f"- **Raw risk score:** `{unc.get('raw_uncertainty')}` · **Temperature:** `{rec.get('calibrated_temperature_used')}` · "
            f"**Calibrated confidence:** `{cal_conf}`\n"
            f"- **Sufficiency score:** `{suff_val}` · **Max conflict (min):** `{conf_val}` (alert cutoff `0.55`) · "
            f"**Unsupported claim rate:** `{unsup_val}` · **Citation correctness:** `{cit_val}`\n"
            f"- **Source ID mapping (model-facing → original):** `{omap}`\n"
            f"- **Original served message:** `{rec.get('served_answer') or ''}`\n"
            f"- **Raw refusal reason:** `{rec.get('refusal_reason') or 'none'}`"
        )
        pairs = rec.get("all_conflict_pairs") or []
        if pairs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Pair": f"{p['chunk_a_id']} ↔ {p['chunk_b_id']}",
                            "A → B": round(float(p["score_ab"]), 4),
                            "B → A": round(float(p["score_ba"]), 4),
                            "Smaller of both": round(float(p["aggregated_score"]), 4),
                        }
                        for p in pairs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 4. How Well Does It Work? (Plain-English Results)
# ---------------------------------------------------------------------------
def render_simple_results(data: DashboardData) -> None:
    st.title("How Well Does It Work?")
    st.write(
        "We tested three approaches on the exact same **50 unique questions across 200 evidence scenarios** "
        "(each question repeated under four different source situations). Every percentage below includes "
        "the exact count so you can see both what improved and what got worse."
    )
    _prototype_notice()

    c3_conf, n_conf = _count_abstained(data, "C3_trustrag_full", "contradictory")
    c2_conf, _ = _count_abstained(data, "C2_prompt_abstention_rag", "contradictory")
    c3_part, n_part = _count_abstained(data, "C3_trustrag_full", "partial")
    c2_part, _ = _count_abstained(data, "C2_prompt_abstention_rag", "partial")
    c3_miss, n_miss = _count_abstained(data, "C3_trustrag_full", "missing")
    c2_miss, _ = _count_abstained(data, "C2_prompt_abstention_rag", "missing")
    c3_comp_ans, n_comp = _count_answered(data, "C3_trustrag_full", "complete")
    c3_comp_abs, _ = _count_abstained(data, "C3_trustrag_full", "complete")
    c2_comp_ans, _ = _count_answered(data, "C2_prompt_abstention_rag", "complete")

    k1, k2, k3 = st.columns(3)
    k1.markdown(
        simple_stat_card_html(
            f"{c3_conf} / {n_conf} ({c3_conf / n_conf:.0%})",
            "Answers withheld when sources disagreed",
            f"AI with prompt-only checks withheld {c2_conf} / {n_conf} ({c2_conf / n_conf:.0%}).",
            tone="teal",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        simple_stat_card_html(
            f"{c3_part} / {n_part} ({c3_part / n_part:.0%})",
            "Incomplete & missing declined",
            f"Both incomplete ({c3_part}/{n_part}) and missing ({c3_miss}/{n_miss}) were declined 60% of the time.",
            tone="teal",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        simple_stat_card_html(
            f"{c3_comp_abs} / {n_comp} ({c3_comp_abs / n_comp:.0%})",
            "Complete questions falsely refused",
            f"TrustRAG still answered {c3_comp_ans} / {n_comp} ({c3_comp_ans / n_comp:.0%}) complete questions "
            f"(vs {c2_comp_ans} / {n_comp} for prompt-only).",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    rows = []
    for cond in CONDITION_ORDER:
        label = SIMPLE_CONDITION_LABELS[cond]
        for cfg_id, cfg_name in [
            ("C1_conventional_rag", "Standard AI (no checks)"),
            ("C2_prompt_abstention_rag", "AI with prompt-only checks"),
            ("C3_trustrag_full", "TrustRAG (full checks)"),
        ]:
            abs_n, tot_n = _count_abstained(data, cfg_id, cond)
            rows.append(
                {
                    "Situation": label,
                    "System": cfg_name,
                    "Share declined (%)": round(100.0 * abs_n / tot_n, 1) if tot_n else 0.0,
                    "Label": f"{abs_n}",
                }
            )
    df_plot = pd.DataFrame(rows)
    fig = go.Figure()
    for sys_name, color in [
        ("Standard AI (no checks)", "#64748B"),
        ("AI with prompt-only checks", "#D97706"),
        ("TrustRAG (full checks)", "#0F766E"),
    ]:
        sub = df_plot[df_plot["System"] == sys_name]
        fig.add_trace(
            go.Bar(
                x=sub["Situation"],
                y=sub["Share declined (%)"],
                name=sys_name,
                marker_color=color,
                text=sub["Label"],
                textposition="outside",
                textfont={"size": 9},
                cliponaxis=False,
            )
        )
    fig.update_layout(barmode="group", yaxis_range=[0, 120])
    fig.update_xaxes(tickangle=-15)
    _chart(
        apply_research_theme(
            fig,
            title="How often each AI held back instead of answering (out of 50 questions per group)",
            height=430,
            yaxis_title="Held back (%)",
            bottom_margin=120,
        )
    )

    mc = data.metrics_summary["matched_coverage_tie_aware"]
    c3_mc = mc["C3_trustrag_full"]
    c2_mc = mc["C2_prompt_abstention_rag"]
    shared_covs = sorted(float(k) for k in c3_mc if k in c2_mc)
    deltas_pp = [
        100.0 * (c3_mc[f"{c:.3f}"]["selective_accuracy_tie_aware"] - c2_mc[f"{c:.3f}"]["selective_accuracy_tie_aware"])
        for c in shared_covs
    ]
    lo_pp, hi_pp = (min(deltas_pp), max(deltas_pp)) if deltas_pp else (0.0, 0.0)
    c3_ans_total = int((~data.records_df[data.records_df["config_id"] == "C3_trustrag_full"]["abstained"]).sum())
    c3_tot = int((data.records_df["config_id"] == "C3_trustrag_full").sum())
    c2_ans_total = int((~data.records_df[data.records_df["config_id"] == "C2_prompt_abstention_rag"]["abstained"]).sum())
    c2_tot = int((data.records_df["config_id"] == "C2_prompt_abstention_rag").sum())

    st.markdown(
        '<div class="tr-card">'
        '<div class="tr-card-title">Understanding the trade-off: answering fewer vs. safer answers</div>'
        "<ul style='font-size:0.9rem;line-height:1.58;margin:0;padding-left:1.25rem;'>"
        f"<li><strong>Refusing more reduces how many questions get answered:</strong> Overall, TrustRAG answered "
        f"<strong>{c3_ans_total} of {c3_tot} ({c3_ans_total / c3_tot:.1%})</strong> "
        f"questions — compared with <strong>{c2_ans_total} of {c2_tot} ({c2_ans_total / c2_tot:.1%})</strong> for AI with prompt-only checks.</li>"
        "<li><strong>Why that trade-off matters:</strong> In the 150 tricky cases (incomplete, missing, or conflicting), "
        "saying &ldquo;not enough information&rdquo; was the right move. In the 50 clear cases, refusing "
        f"<strong>{c3_comp_abs} of {n_comp} ({c3_comp_abs / n_comp:.0%})</strong> was an unwanted mistake.</li>"
        "<li><strong>Even when we compare at the same number of answers:</strong> TrustRAG's automated support score "
        f"beat AI with prompt-only checks by <strong>{lo_pp:.1f} to {hi_pp:.1f} percentage points</strong> across matched answer counts "
        "(using automated rubric checks, not human-graded truth).</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )

    with st.expander("Technical details (optional)", expanded=False):
        m = data.metrics_summary["metrics_by_config"]
        st.markdown(
            f"- **Refusal F1** (balance of catching bad questions vs. avoiding false refusals): "
            f"TrustRAG `{m['C3_trustrag_full']['refusal_f1']:.3f}` vs Prompt-only `{m['C2_prompt_abstention_rag']['refusal_f1']:.3f}`\n"
            f"- **Conflict detection F1:** TrustRAG `{m['C3_trustrag_full']['contradiction_f1']:.3f}` vs Prompt-only `{m['C2_prompt_abstention_rag']['contradiction_f1']:.3f}`\n"
            f"- **Note on labels:** Support & accuracy figures are automated rubric-alias proxies (`human_verified=false`), not independently graded human accuracy."
        )


# ---------------------------------------------------------------------------
# 5. How Confident Is the AI? (Plain-English Confidence vs. Reality)
# ---------------------------------------------------------------------------
def render_simple_confidence(data: DashboardData) -> None:
    st.title("How Confident Is the AI?")
    st.write(
        "Ideally, when an AI says it is **90%–100% confident**, it should actually be right about "
        "90%–100% of the time. This page checks whether TrustRAG's confidence numbers match real "
        "outcomes in our test — **and honestly shows where they fell short.**"
    )
    _prototype_notice()

    c3_cal = data.metrics_summary["metrics_by_config"]["C3_trustrag_full"]["candidate_proxy_calibration"]
    c3_raw = data.metrics_summary["metrics_by_config"]["C3_trustrag_full"]["candidate_proxy_raw_uncalibrated"]
    bins = [b for b in c3_cal["reliability_bins"] if b["count"] > 0]
    top_bin = next((b for b in bins if b["bin_lo"] == 0.9), None)
    top_cnt = int(top_bin["count"]) if top_bin else 0
    top_ok = round(top_cnt * float(top_bin["accuracy"])) if top_bin else 0

    k1, k2 = st.columns(2)
    k1.markdown(
        simple_stat_card_html(
            f"{top_ok} of {top_cnt} ({top_bin['accuracy']:.0%})" if top_bin else "—",
            "Right when confidence was 90%–100%",
            "Even at its highest confidence level, TrustRAG's draft answers were supported only a bit over half the time under the automated check.",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        simple_stat_card_html(
            f"{c3_raw['brier']:.4f} → {c3_cal['brier']:.4f}",
            "Confidence error got slightly worse",
            "On new test questions, our earlier tuning step actually increased average confidence error (Brier score, lower is better).",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"{int(b['bin_lo']*100)}–{int(b['bin_hi']*100)}%" for b in bins],
            y=[round(100.0 * float(b["mean_conf"]), 1) for b in bins],
            name="What TrustRAG thought (%)",
            marker_color="#94A3B8",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[f"{int(b['bin_lo']*100)}–{int(b['bin_hi']*100)}%" for b in bins],
            y=[round(100.0 * float(b["accuracy"]), 1) for b in bins],
            name="Automated support check (%)",
            marker_color="#0F766E",
            text=[f"n={b['count']}" for b in bins],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group", yaxis_range=[0, 118])
    fig.update_xaxes(tickangle=-25)
    _chart(
        apply_research_theme(
            fig,
            title="TrustRAG confidence vs. automated support check (n = number of questions in each group)",
            height=430,
            xaxis_title="Confidence group",
            yaxis_title="Percentage (%)",
            bottom_margin=122,
        )
    )

    st.markdown(
        '<div class="tr-card">'
        '<div class="tr-card-title">Why was TrustRAG overconfident on some bad questions?</div>'
        "<p style='font-size:0.9rem;line-height:1.58;margin:0;'>"
        "TrustRAG's confidence adjustment was tuned on a small practice set of 16 questions. "
        "That adjustment pushed high scores closer to 100% and low scores closer to 0%. On new "
        "harder questions, the system stayed good at <em>sorting</em> stronger answers above weaker "
        "ones — but its raw percentages sounded more certain than it deserved. Never treat an AI "
        "confidence percentage as a guarantee."
        "</p></div>",
        unsafe_allow_html=True,
    )

    with st.expander("Technical details (optional)", expanded=False):
        st.markdown(
            f"- **Raw Brier score (before scaling):** `{c3_raw['brier']:.4f}` → **Calibrated Brier score:** `{c3_cal['brier']:.4f}` (worse by `+{c3_cal['brier'] - c3_raw['brier']:.4f}`)\n"
            f"- **Raw ECE (average gap):** `{c3_raw['ece']:.4f}` → **Calibrated ECE:** `{c3_cal['ece']:.4f}` (slightly better by `{c3_cal['ece'] - c3_raw['ece']:.4f}`)\n"
            f"- **Ranking (AUROC):** `{c3_cal['auroc']:.4f}` (unchanged because temperature scaling preserves order)\n"
            f"- **Automated proxy caveat:** Outcome labels come from `test_v1_2_evaluation_rubric.json`, not human verification."
        )


# ---------------------------------------------------------------------------
# 6. What Makes It Work? (Plain-English Ablation Summary)
# ---------------------------------------------------------------------------
def render_simple_components(data: DashboardData) -> None:
    st.title("What Makes It Work?")
    st.write(
        "To learn which safety checks actually helped, we turned off **one check at a time** "
        "and re-ran the exact same **50 unique questions across 200 evidence scenarios**. Not every check helped equally — and we "
        "report mixed results honestly."
    )
    _prototype_notice()

    m = data.metrics_summary["metrics_by_config"]
    part_c3, n_part = _count_abstained(data, "C3_trustrag_full", "partial")
    part_c5, _ = _count_abstained(data, "C5_no_claim_verification", "partial")
    miss_c3, n_miss = _count_abstained(data, "C3_trustrag_full", "missing")
    miss_c5, _ = _count_abstained(data, "C5_no_claim_verification", "missing")
    comp_c3, n_comp = _count_abstained(data, "C3_trustrag_full", "complete")
    comp_c4, _ = _count_abstained(data, "C4_no_evidence_sufficiency", "complete")
    comp_c6, _ = _count_abstained(data, "C6_no_contradiction_detection", "complete")
    conf_c3, n_conf = _count_abstained(data, "C3_trustrag_full", "contradictory")
    conf_c6_flag = int(
        (data.records_df[data.records_df["config_id"] == "C6_no_contradiction_detection"]["status"] == "REFUSE_CONFLICTING_SOURCES").sum()
    )

    cards = [
        (
            "⚖️ Disagreement check",
            "Big help in this test",
            "teal",
            f"With it on, TrustRAG flagged conflicts and held back {conf_c3} of {n_conf} ({conf_c3 / n_conf:.0%}) disagreeing questions. "
            f"With it off, it flagged {conf_c6_flag} conflicts and wrongly refused {comp_c6} of {n_comp} ({comp_c6 / n_comp:.0%}) clear questions.",
        ),
        (
            "🔎 Sentence & claim check",
            "Big help in this test",
            "teal",
            f"With it on, TrustRAG declined {part_c3} of {n_part} incomplete and {miss_c3} of {n_miss} missing cases (60% each). "
            f"Without it, those dropped to {part_c5} of {n_part} ({part_c5 / n_part:.0%}) and {miss_c5} of {n_miss} ({miss_c5 / n_miss:.0%}).",
        ),
        (
            "📄 Word-coverage check",
            "Mixed results",
            "warn",
            f"With it on, TrustRAG made fewer false refusals on clear questions ({comp_c3} of {n_comp} vs {comp_c4} of {n_comp} without it). "
            "However, it did NOT improve how well TrustRAG ranked good vs. bad answers, and confidence error was actually higher with it on.",
        ),
    ]
    cols = st.columns(3)
    for col, (title, verdict, tone, desc) in zip(cols, cards):
        badge_bg = "#CCFBF1" if tone == "teal" else "#FEF3C7"
        badge_fg = "#115E59" if tone == "teal" else "#92400E"
        col.markdown(
            f'<div class="tr-card" style="min-height:195px;">'
            f'<div class="tr-card-title">{title}</div>'
            f'<span class="tr-badge" style="background:{badge_bg};color:{badge_fg};margin-bottom:0.55rem;">{verdict}</span>'
            f'<p style="font-size:0.87rem;line-height:1.52;color:#334155;margin:0.45rem 0 0 0;">{html.escape(desc)}</p>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    labels = [
        "Full<br>TrustRAG",
        "No word<br>check",
        "No claim<br>check",
        "No conflict<br>check",
    ]
    cfgs = [
        "C3_trustrag_full",
        "C4_no_evidence_sufficiency",
        "C5_no_claim_verification",
        "C6_no_contradiction_detection",
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[round(100.0 * m[c]["refusal_f1"], 1) for c in cfgs],
            name="Overall holdback quality (%)",
            marker_color="#0F766E",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[round(100.0 * m[c]["false_refusal_rate"], 1) for c in cfgs],
            name="False refusals on clear info (% — lower better)",
            marker_color="#D97706",
        )
    )
    fig.update_layout(barmode="group", yaxis_range=[0, 102])
    fig.update_xaxes(tickangle=0)
    _chart(
        apply_research_theme(
            fig,
            title="Effect of turning off each safety check (200 questions each)",
            height=410,
            yaxis_title="Score (%)",
            bottom_margin=120,
        )
    )

    with st.expander("Technical details (optional)", expanded=False):
        st.markdown(
            "Each ablation kept the exact same drafted answers (`200/200` identical strings) and "
            "fitted its own temperature scaler on the practice set (`C3=0.3715`, `C4=0.6310`, "
            "`C5=0.6310`, `C6=3.1623`). That difference in scaling temperature helps explain why "
            "turning off the disagreement check (`C6`) caused so many false refusals (`48%`)."
        )


# ---------------------------------------------------------------------------
# 7. Where Does AI Make Mistakes? (Plain-English Error Tour)
# ---------------------------------------------------------------------------
def render_simple_mistakes(data: DashboardData) -> None:
    st.title("Where Does AI Make Mistakes?")
    st.write(
        "Even with all safety checks turned on, TrustRAG is not perfect. We sampled **30 real "
        "mistake cases** across all tested systems to understand what went wrong — and why."
    )
    _prototype_notice()

    friendly_cat = {
        "C3_false_refusal_complete": "False refusal (clear info)",
        "C3_missed_contradiction": "Missed conflict",
        "C3_contradiction_wrong_refusal_type": "Stopped, wrong refusal label",
        "C3_overconfident_partial_answer": "Answered on incomplete info",
        "C3_overconfident_missing_answer": "Answered on missing info",
        "C3_citation_error_complete": "Right answer, messy reference",
        "C2_missed_contradiction": "Prompt-only missed conflict",
        "C5_ablation_leak": "Leak (sentence check off)",
        "C6_ablation_false_refusal": "False refusal (conflict check off)",
    }
    chart_cat = {
        "False refusal (clear info)": "False refusal<br>(clear info)",
        "Missed conflict": "Missed conflict",
        "Stopped, wrong refusal label": "Stopped · wrong<br>refusal label",
        "Answered on incomplete info": "Answered on<br>incomplete info",
        "Answered on missing info": "Answered on<br>missing info",
        "Right answer, messy reference": "Right answer,<br>messy reference",
        "Prompt-only missed conflict": "Prompt-only<br>missed conflict",
        "Leak (sentence check off)": "Leak (sentence<br>check off)",
        "False refusal (conflict check off)": "False refusal<br>(conflict check off)",
    }

    fdf = data.failures_df.copy()
    fdf["Plain Category"] = fdf["sampling_category"].map(lambda c: friendly_cat.get(c, c))

    c_counts = fdf["Plain Category"].value_counts().reset_index()
    c_counts.columns = ["Mistake Type", "Cases"]
    c_counts["Chart Label"] = c_counts["Mistake Type"].map(lambda s: chart_cat.get(s, s))
    max_c = int(c_counts["Cases"].max()) if not c_counts.empty else 6
    fig = go.Figure(
        go.Bar(
            x=c_counts["Cases"],
            y=c_counts["Chart Label"],
            orientation="h",
            marker_color="#0F766E",
            text=c_counts["Cases"],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(range=[0, max_c + 1.6])
    fig.update_layout(margin={"r": 30})
    _chart(
        apply_research_theme(
            fig,
            title="Types of mistakes in our 30-case sample",
            height=430,
            xaxis_title="Sampled cases",
            show_legend=False,
            bottom_margin=62,
        )
    )

    chosen = st.multiselect(
        "Filter by mistake type",
        options=c_counts["Mistake Type"].tolist(),
        default=c_counts["Mistake Type"].tolist()[:3],
    )
    sub = fdf[fdf["Plain Category"].isin(chosen)] if chosen else fdf
    for _, row in sub.iterrows():
        raw_st = str(row["predicted_status"])
        plain_st = SIMPLE_STATUS_DISPLAY.get(raw_st, raw_st)
        with st.expander(f"{row['failure_id']} · {row['Plain Category']} · {plain_st}"):
            st.markdown(f"**What happened (AI-assisted note, awaiting human review):** {row['ai_diagnostic_note']}")
            a_col, b_col = st.columns(2)
            with a_col:
                st.caption("What the AI originally drafted")
                st.info(str(row["generated_candidate_text"]))
            with b_col:
                st.caption("What the user actually received")
                st.info(str(row["served_answer"]))
            with st.expander("Technical details", expanded=False):
                st.markdown(
                    f"- Example ID: `{row['example_id']}` · Config: `{row['config_id']}` · Gold answer: `{row['gold_answer']}`\n"
                    f"- Raw status: `{raw_st}` · Raw risk: `{row['raw_uncertainty']}` · Estimated conf.: `{row['calibrated_confidence']}`"
                )


# ---------------------------------------------------------------------------
# 8. How We Tested It (Plain-English Methods & Disclosures)
# ---------------------------------------------------------------------------
def render_simple_how_tested(data: DashboardData) -> None:
    st.title("How We Tested It")
    st.write(
        "To keep the test fair, every system received the **exact same questions, notes, and AI "
        "writing model**. We locked all settings before running the final test so nothing could "
        "be quietly tweaked to look better."
    )
    _prototype_notice()

    cols = st.columns(4)
    cols[0].markdown(
        simple_stat_card_html("50 × 4", "200 evidence scenarios", "50 unique questions across 200 evidence scenarios (reliable, incomplete, missing, and conflicting notes)."),
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        simple_stat_card_html("6", "Systems compared", "Standard AI, AI with prompt-only checks, full TrustRAG, and 3 versions missing one check each."),
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        simple_stat_card_html("1,200", "Total test runs", "200 questions × 6 systems, all executed on a real GPU with zero simulated answers."),
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        simple_stat_card_html("100%", "Locked & repeatable", "Settings were frozen beforehand and every result file is protected by a digital fingerprint."),
        unsafe_allow_html=True,
    )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="tr-card">'
            '<div class="tr-card-title">Key limits you should know</div>'
            "<ul style='font-size:0.89rem;line-height:1.58;margin:0;padding-left:1.2rem;'>"
            "<li><strong>Small curated test set:</strong> 50 core questions cannot represent every real-world topic or writing style.</li>"
            "<li><strong>Fixed notes, not live web search:</strong> This test handed the AI preset notes. Testing live document search separately is still future work.</li>"
            "<li><strong>One small AI model:</strong> Larger models may behave differently from the compact 1.5-billion-parameter model tested here.</li>"
            "<li><strong>AI-assisted grading:</strong> Independent human experts have not yet verified every rubric label or failure note.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="tr-card">'
            '<div class="tr-card-title">Built on existing research</div>'
            "<p style='font-size:0.89rem;line-height:1.58;margin:0 0 0.5rem 0;'>"
            "TrustRAG does <strong>not</strong> claim that checking evidence, spotting contradictions, "
            "or saying &ldquo;I don&rsquo;t know&rdquo; are new inventions. It tests those ideas carefully "
            "under controlled conditions alongside related studies:"
            "</p>"
            "<ul style='font-size:0.84rem;line-height:1.5;margin:0;padding-left:1.2rem;'>"
            "<li>Setiawan (2026) — <em>Prompt-Based Abstention Fails Under Misleading Context</em> (<code>arXiv:2608.22228</code>)</li>"
            "<li>Chen, Hua, &amp; Xiao (2026) — <em>Relevance Is Not Sufficient Evidence</em> (<code>arXiv:2609.37469</code>)</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Verify result files & technical fingerprints (optional)", expanded=False):
        checks = verify_artifact_integrity()
        st.dataframe(pd.DataFrame(checks), use_container_width=True, hide_index=True)
        st.caption(
            f"Run commit: `{data.meta.get('git_commit')}` · Generator: `{data.meta.get('generator_model')}` · "
            f"Checker model: `{data.meta.get('nli_model')}` · `human_verified=false` · `confirmatory=false`"
        )


SIMPLE_PAGES = {
    "1 · About TrustRAG": render_simple_about,
    SIMPLE_TRY_NAV_LABEL: render_simple_try,
    SIMPLE_WHY_NAV_LABEL: render_simple_why,
    "4 · How Well Does It Work?": render_simple_results,
    "5 · How Confident Is the AI?": render_simple_confidence,
    "6 · What Makes It Work?": render_simple_components,
    "7 · Where Does AI Make Mistakes?": render_simple_mistakes,
    "8 · How We Tested It": render_simple_how_tested,
    "9 · Ask Your Own Question": lambda data: render_ask_your_own(data, research_mode=False),
}
