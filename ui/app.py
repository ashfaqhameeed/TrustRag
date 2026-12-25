"""TrustRAG interactive research dashboard (Phase 8, offline artifact replay).

Launch from D:\\TrustRAG:
    D:\\TrustRAG\\venv\\Scripts\\streamlit.exe run ui\\app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ui.data_loader import ArtifactLoadError, DashboardData, load_dashboard_data  # noqa: E402
from ui.theme import RESEARCH_CSS  # noqa: E402
from ui.views import (  # noqa: E402
    render_ablation_analysis,
    render_calibration_explorer,
    render_evidence_inspector,
    render_experimental_analytics,
    render_failure_explorer,
    render_methodology_reproducibility,
    render_playground,
    render_research_overview,
)

PAGES = {
    "1 · Research Overview": render_research_overview,
    "2 · TrustRAG Playground": render_playground,
    "3 · Evidence Inspector": render_evidence_inspector,
    "4 · Experimental Analytics": render_experimental_analytics,
    "5 · Calibration Explorer": render_calibration_explorer,
    "6 · Ablation Analysis": render_ablation_analysis,
    "7 · Failure Explorer": render_failure_explorer,
    "8 · Methodology & Reproducibility": render_methodology_reproducibility,
}


@st.cache_data(show_spinner="Loading verified Phase 7 experimental artifacts…")
def _cached_load_data() -> DashboardData:
    return load_dashboard_data()


def main() -> None:
    st.set_page_config(
        page_title="TrustRAG Research Dashboard",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(RESEARCH_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            '<div style="padding:0.25rem 0 0.75rem 0;border-bottom:1px solid #E2E8F0;margin-bottom:0.75rem;">'
            '<div style="font-size:1.15rem;font-weight:700;color:#0F172A;">TrustRAG</div>'
            '<div style="font-size:0.75rem;color:#64748B;">Controlled RAG Verification Audit</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        selected_page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
        st.markdown(
            '<div style="font-size:0.74rem;color:#475569;line-height:1.55;">'
            '<strong>Mode:</strong> Offline Artifact Replay<br>'
            '<strong>Run:</strong> 1,200 T4 evals (<code>7108cfe</code>)<br>'
            '<strong>Policy:</strong> Phase 5E frozen<br>'
            '<strong>Status:</strong> Exploratory · <code>human_verified=false</code><br>'
            '<strong>Addendum:</strong> Phase 8B tie-aware RC'
            "</div>",
            unsafe_allow_html=True,
        )

    try:
        data = _cached_load_data()
    except ArtifactLoadError as exc:
        st.error(f"Could not load TrustRAG experimental artifacts: {exc}")
        st.info("Verify you launched Streamlit from `D:\\TrustRAG` and all Phase 7 files exist in `experiments/artifacts/`.")
        return
    except Exception as exc:
        st.error(f"Unexpected error initializing dashboard ({exc.__class__.__name__}): {exc}")
        return

    try:
        PAGES[selected_page](data)
    except Exception as exc:
        st.error(f"Error rendering page '{selected_page}' ({exc.__class__.__name__}): {exc}")


if __name__ == "__main__":
    main()
