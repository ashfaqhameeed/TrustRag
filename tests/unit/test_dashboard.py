"""Phase 8 dashboard tests: data loader, filters, metric consistency, provenance & 8-page AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from ui.data_loader import (
    CONFIG_ORDER,
    GLOSSARY_TERMS,
    SCENARIO_PRESETS,
    SIMPLE_STATUS_DISPLAY,
    ArtifactLoadError,
    compute_filtered_kpis,
    dataframe_to_csv_bytes,
    explain_decision_plain,
    filter_records_df,
    load_dashboard_data,
    verify_artifact_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dashboard_data_loads_all_genuine_phase7_artifacts() -> None:
    data = load_dashboard_data()
    assert len(data.records) == 1200
    assert len(data.records_df) == 1200
    assert len(data.benchmark_by_example) == 200
    assert len(data.rubric["questions"]) == 50
    assert len(data.failures_df) == 30
    assert int(data.records_df["is_mock"].sum()) == 0
    assert int(data.records_df["opaque_id_leak_detected"].sum()) == 0
    assert data.meta["git_commit"] == "7108cfe"
    assert data.resume_check["resume_idempotent"] is True


def test_dashboard_missing_artifact_raises_clean_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(ArtifactLoadError, match="Required artifact missing"):
        load_dashboard_data({"results_jsonl": missing_path})


def test_dashboard_filters_and_metric_consistency_match_phase7_summary() -> None:
    data = load_dashboard_data()
    summary = data.metrics_summary["metrics_by_config"]
    for cid in CONFIG_ORDER:
        sub = filter_records_df(data.records_df, configs=[cid])
        assert len(sub) == 200
        kpis = compute_filtered_kpis(sub)
        expected = summary[cid]
        assert kpis["coverage"] == pytest.approx(expected["coverage"], abs=1e-4)
        assert kpis["abstain_rate"] == pytest.approx(expected["abstain_rate"], abs=1e-4)
        assert kpis["appropriate_abstention"] == pytest.approx(
            expected["appropriate_abstention_agreement"], abs=1e-4
        )
        assert kpis["refusal_f1"] == pytest.approx(expected["refusal_f1"], abs=1e-4)
        assert kpis["false_refusal_rate"] == pytest.approx(
            expected["false_refusal_rate"], abs=1e-4
        )

    # Condition & search filters
    c3_contra = filter_records_df(
        data.records_df,
        configs=["C3_trustrag_full"],
        conditions=["contradictory"],
    )
    assert len(c3_contra) == 50
    t005 = filter_records_df(data.records_df, search="T005")
    assert len(t005) == 24  # 6 configs * 4 conditions
    empty = filter_records_df(data.records_df, search="__no_such_id__")
    assert compute_filtered_kpis(empty)["n"] == 0


def test_dashboard_provenance_hashes_and_csv_export() -> None:
    checks = verify_artifact_integrity()
    assert len(checks) == 8
    assert all(row["Status"] == "VERIFIED" for row in checks), checks
    # Must expose clean repo-relative POSIX paths (no Windows absolute drive prefix)
    assert all(":\\" not in row["Repository Path"] and not row["Repository Path"].startswith("/") for row in checks)

    data = load_dashboard_data()
    csv_bytes = dataframe_to_csv_bytes(data.comparison_df)
    text = csv_bytes.decode("utf-8")
    assert "C3_trustrag_full" in text
    assert "C6_no_contradiction_detection" in text


def test_phase8b_addendum_tie_handling_and_nli_honesty() -> None:
    data = load_dashboard_data()
    assert data.phase8b_addendum is not None
    tie_rc = data.phase8b_addendum["tie_aware_risk_coverage"]
    assert tie_rc["C1_conventional_rag"]["aurc_tie_aware"] == pytest.approx(0.7550, abs=1e-4)
    assert tie_rc["C2_prompt_abstention_rag"]["aurc_tie_aware"] == pytest.approx(0.7372, abs=1e-4)
    # C1 constant risk must be flat 0.755 across coverage (no insertion-order dip to 0.0)
    assert tie_rc["C1_conventional_rag"]["risks"][0] == pytest.approx(0.7550, abs=1e-4)

    cal_c3 = data.phase8b_addendum["pre_vs_post_calibration"]["C3_trustrag_full"]
    assert cal_c3["raw_brier"] == pytest.approx(0.2102, abs=1e-4)
    assert cal_c3["cal_brier"] == pytest.approx(0.2406, abs=1e-4)
    assert cal_c3["raw_ece"] == pytest.approx(0.2949, abs=1e-4)
    assert cal_c3["cal_ece"] == pytest.approx(0.2857, abs=1e-4)

    # T001_contradictory independent cross-passage NLI maxima sum > 1.0
    t001 = data.by_key["C3_trustrag_full::T001_contradictory"]
    cv0 = t001["claim_verifications"][0]
    assert cv0["is_conflicted"] is True
    assert cv0["entailment_prob"] + cv0["contradiction_prob"] > 1.0

    # Views must NEVER stack independent aggregated NLI scores or use absolute overclaims
    views_src = (REPO_ROOT / "ui/views.py").read_text(encoding="utf-8")
    assert 'barmode="stack"' not in views_src
    assert 'barmode="group"' in views_src
    assert "strongly essential" not in views_src.lower()
    assert "0.2102" in views_src and "0.2406" in views_src
    assert "ui/requirements-dashboard.txt" in views_src


def test_simple_status_labels_explanations_and_scenarios() -> None:
    assert SIMPLE_STATUS_DISPLAY == {
        "ANSWER": "Answer available",
        "ANSWER_WITH_CAUTION": "Answer with caution",
        "REFUSE_INSUFFICIENT_EVIDENCE": "Not enough information",
        "REFUSE_CONFLICTING_SOURCES": "Conflicting information detected",
    }
    assert len(SCENARIO_PRESETS) >= 4
    groups = {p["group"] for p in SCENARIO_PRESETS}
    assert groups == {"complete", "partial", "missing", "contradictory"}
    outcomes = {p["outcome"] for p in SCENARIO_PRESETS}
    assert outcomes == {"Success", "Mistake"}
    assert len(GLOSSARY_TERMS) >= 12

    data = load_dashboard_data()
    # Conflict caught
    e1 = explain_decision_plain(
        data.by_key["C3_trustrag_full::T001_contradictory"],
        data.benchmark_by_example["T001_contradictory"],
    )
    assert e1["friendly_status"] == "Conflicting information detected"
    assert e1["agreed_with_target"] is True

    # False refusal on complete
    e2 = explain_decision_plain(
        data.by_key["C3_trustrag_full::T018_complete"],
        data.benchmark_by_example["T018_complete"],
    )
    assert e2["friendly_status"] == "Not enough information"
    assert e2["agreed_with_target"] is False
    assert any("unnecessary refusal" in r.lower() for r in e2["reasons"])

    # Missed conflict (T044_contradictory)
    e3 = explain_decision_plain(
        data.by_key["C3_trustrag_full::T044_contradictory"],
        data.benchmark_by_example["T044_contradictory"],
    )
    assert e3["friendly_status"] == "Answer available"
    assert e3["agreed_with_target"] is False
    assert any("missed disagreement" in r.lower() for r in e3["reasons"])

    # Bracketed abstention parser slip (T033_partial)
    e4 = explain_decision_plain(
        data.by_key["C3_trustrag_full::T033_partial"],
        data.benchmark_by_example["T033_partial"],
    )
    assert any("square brackets" in r.lower() for r in e4["reasons"])


def test_streamlit_dual_mode_all_16_pages_and_state_persistence() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = str(REPO_ROOT / "ui/app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial load exception: {at.exception}"

    # Default mode must be Simple Mode with exact homepage headline & Phase 9A wording
    mode_radio = at.sidebar.radio(key="view_mode")
    assert mode_radio.value == "Simple Mode"
    home_html = "\n".join(m.value for m in at.markdown)
    assert "AI that knows when not to answer." in home_html
    assert "49 of 50" in home_html
    assert "Answers withheld when sources disagreed" in home_html
    assert "conflicts caught" not in home_html.lower()
    assert "AI with prompt-only checks" in home_html
    assert "0 of 50" in home_html
    assert "6 of 50" in home_html

    # Prominent 'Try TrustRAG' CTA navigates to page 2
    at.button(key="home_try_btn").click().run()
    assert not at.exception
    assert at.sidebar.radio(key="simple_nav").value == "2 · Try TrustRAG"

    # Clicking a scenario preset updates shared state (incl. missing success T009)
    at.button(key="simple_preset_T009_missing").click().run()
    assert not at.exception
    assert at.session_state["pg_base"] == "T009"
    assert at.session_state["pg_cond"] == "missing"

    at.button(key="simple_preset_T018_complete").click().run()
    assert not at.exception
    assert at.session_state["pg_base"] == "T018"
    assert at.session_state["pg_cond"] == "complete"

    # Render ALL 9 Simple Mode pages (8 original + Ask Your Own Question) with zero exceptions
    simple_options = list(at.sidebar.radio(key="simple_nav").options)
    assert len(simple_options) == 9
    simple_texts: dict[str, str] = {}
    for page in simple_options:
        at.sidebar.radio(key="simple_nav").set_value(page).run()
        assert not at.exception, f"Exception on Simple Mode page {page!r}: {at.exception}"
        simple_texts[page] = "\n".join(m.value for m in at.markdown)

    # Verify numerical & copy consistency with genuine Phase 7 summary
    assert "50 unique questions across 200 evidence scenarios" in simple_texts["4 · How Well Does It Work?"]
    assert "49 / 50 (98%)" in simple_texts["4 · How Well Does It Work?"]
    assert "0 / 50 (0%)" in simple_texts["4 · How Well Does It Work?"]
    assert "6 / 50 (12%)" in simple_texts["4 · How Well Does It Work?"]
    assert "35 of 64" in simple_texts["5 · How Confident Is the AI?"]
    assert "0.2102" in simple_texts["5 · How Confident Is the AI?"]
    assert "0.2406" in simple_texts["5 · How Confident Is the AI?"]
    assert "citation support" in simple_texts["3 · Why This Answer?"].lower()

    # Verify Phase 9C end-to-end saved-run integration on page 9
    assert "6.25%" in simple_texts["9 · Ask Your Own Question"]
    assert "75%" in simple_texts["9 · Ask Your Own Question"]
    assert "solar inverter" in simple_texts["9 · Ask Your Own Question"].lower()

    # Switch to Research Mode — scenario selection MUST be preserved!
    at.sidebar.radio(key="view_mode").set_value("Research Mode").run()
    assert not at.exception
    assert at.session_state["pg_base"] == "T018"
    assert at.session_state["pg_cond"] == "complete"

    # Render ALL 9 Research Mode pages (8 original + Ask Your Own Question) with zero exceptions
    research_options = list(at.sidebar.radio(key="research_nav").options)
    assert len(research_options) == 9
    for page in research_options:
        at.sidebar.radio(key="research_nav").set_value(page).run()
        assert not at.exception, f"Exception on Research Mode page {page!r}: {at.exception}"

    # Verify Technical Glossary renders on Research Mode sidebar/Methodology page
    research_html = "\n".join(m.value for m in at.markdown)
    assert "Technical Glossary" in research_html or "Brier Score" in research_html

    # Switch back to Simple Mode — state stays preserved
    at.sidebar.radio(key="view_mode").set_value("Simple Mode").run()
    assert not at.exception
    assert at.session_state["pg_base"] == "T018"
    assert at.session_state["pg_cond"] == "complete"


def test_phase9c_saved_17_end_to_end_runs_loaded_and_honest() -> None:
    data = load_dashboard_data()
    assert data.phase9a_demo_records is not None
    assert len(data.phase9a_demo_records) == 16
    assert sum(1 for r in data.phase9a_demo_records if r["is_mock"]) == 0
    assert data.phase9a_custom_result is not None
    assert data.phase9a_custom_result["is_mock"] is False
    assert data.phase9a_custom_result["status"] == "REFUSE_CONFLICTING_SOURCES"
    assert data.phase9a_custom_result["verification_summary"]["max_conflict_score"] == pytest.approx(0.9927, abs=1e-4)
    assert data.phase9a_custom_result["timings_ms"]["end_to_end_query_ms"] == pytest.approx(1712.152, abs=1e-2)
    assert data.phase9c_metrics is not None
    m = data.phase9c_metrics["demo_16_metrics"]
    assert m["overall_coverage"] == pytest.approx(0.0625, abs=1e-4)
    assert m["supported_false_refusal_rate"] == pytest.approx(0.75, abs=1e-4)
    assert m["total_elapsed_s"] == pytest.approx(25.686, abs=1e-3)
    rc = data.phase9c_metrics["supported_root_causes"]
    assert rc["DEMO01"]["primary_cause"] == "retrieval_pollution_off_topic_conflicting_pair"
    assert rc["DEMO03"]["primary_cause"] == "retrieval_pollution_off_topic_conflicting_pair"
    assert rc["DEMO04"]["primary_cause"] == "generator_false_native_abstention"
