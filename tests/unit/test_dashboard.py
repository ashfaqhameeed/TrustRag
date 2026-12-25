"""Phase 8 dashboard tests: data loader, filters, metric consistency, provenance & 8-page AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from ui.data_loader import (
    CONFIG_ORDER,
    ArtifactLoadError,
    compute_filtered_kpis,
    dataframe_to_csv_bytes,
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
    assert len(checks) == 5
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


def test_streamlit_all_8_pages_render_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = str(REPO_ROOT / "ui/app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial load exception: {at.exception}"

    nav_radio = at.sidebar.radio[0]
    page_options = list(nav_radio.options)
    assert len(page_options) == 8

    for page in page_options:
        nav_radio.set_value(page).run()
        assert not at.exception, f"Exception on page {page!r}: {at.exception}"
