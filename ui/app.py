"""TrustRAG dual-audience interactive dashboard (Phase 8C, offline artifact replay).

Supports two viewing modes over the exact same verified Phase 7 artifacts:
- Simple Mode (default): plain-English experience for non-technical readers.
- Research Mode (advanced): full 8-page scientific evaluation interface + glossary.

Launch from repository root:
    streamlit run ui/app.py
    # Windows PowerShell: .\\venv\\Scripts\\streamlit.exe run ui\\app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ui.ask_view import render_ask_your_own  # noqa: E402
from ui.data_loader import (  # noqa: E402
    GLOSSARY_TERMS,
    ArtifactLoadError,
    DashboardData,
    load_dashboard_data,
)
from ui.simple_views import SIMPLE_PAGES  # noqa: E402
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

MODE_SIMPLE = "Simple Mode"
MODE_RESEARCH = "Research Mode"

RESEARCH_PAGES = {
    "1 · Research Overview": render_research_overview,
    "2 · TrustRAG Playground": render_playground,
    "3 · Evidence Inspector": render_evidence_inspector,
    "4 · Experimental Analytics": render_experimental_analytics,
    "5 · Calibration Explorer": render_calibration_explorer,
    "6 · Ablation Analysis": render_ablation_analysis,
    "7 · Failure Explorer": render_failure_explorer,
    "8 · Methodology & Reproducibility": render_methodology_reproducibility,
    "9 · Ask Your Own Question": lambda data: render_ask_your_own(data, research_mode=True),
}

# Backwards-compatible alias referencing the 8 research pages.
PAGES = RESEARCH_PAGES


@st.cache_data(show_spinner="Loading verified Phase 7 experimental artifacts…")
def _cached_load_data() -> DashboardData:
    return load_dashboard_data()


def main() -> None:
    st.set_page_config(
        page_title="TrustRAG — AI That Knows When Not to Answer",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(RESEARCH_CSS, unsafe_allow_html=True)

    # Persistent defaults across navigation and mode switches
    st.session_state.setdefault("view_mode", MODE_SIMPLE)
    st.session_state.setdefault("pg_base", "T001")
    st.session_state.setdefault("pg_cond", "contradictory")
    st.session_state.setdefault("simple_nav", next(iter(SIMPLE_PAGES)))
    st.session_state.setdefault("research_nav", next(iter(RESEARCH_PAGES)))

    # Apply any deferred navigation request BEFORE sidebar radio widgets instantiate
    pending_simple_nav = st.session_state.pop("_pending_simple_nav", None)
    if pending_simple_nav in SIMPLE_PAGES:
        st.session_state["simple_nav"] = pending_simple_nav
    pending_research_nav = st.session_state.pop("_pending_research_nav", None)
    if pending_research_nav in RESEARCH_PAGES:
        st.session_state["research_nav"] = pending_research_nav

    with st.sidebar:
        st.markdown(
            '<div style="padding:0.2rem 0 0.7rem 0;border-bottom:1px solid #E2E8F0;margin-bottom:0.7rem;">'
            '<div style="font-size:1.18rem;font-weight:700;color:#0F172A;">TrustRAG</div>'
            '<div style="font-size:0.75rem;color:#64748B;">Evidence Checking &amp; Safe Abstention</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        selected_mode = st.radio(
            "Viewing Mode",
            [MODE_SIMPLE, MODE_RESEARCH],
            horizontal=True,
            key="view_mode",
            help="Switch freely between plain-English Simple Mode and full Research Mode. Both use the exact same saved experiment data.",
        )

        is_research = selected_mode == MODE_RESEARCH
        pill_cls = "tr-mode-pill research" if is_research else "tr-mode-pill"
        pill_txt = "Advanced · Full Metrics & Logs" if is_research else "Default · Plain-English Guide"
        st.markdown(f'<div class="{pill_cls}">{pill_txt}</div>', unsafe_allow_html=True)

        if is_research:
            selected_page = st.radio(
                "Research Navigation",
                list(RESEARCH_PAGES.keys()),
                key="research_nav",
                label_visibility="collapsed",
            )
        else:
            selected_page = st.radio(
                "Simple Navigation",
                list(SIMPLE_PAGES.keys()),
                key="simple_nav",
                label_visibility="collapsed",
            )

        st.markdown("---")
        if is_research:
            with st.expander("📖 Technical Glossary", expanded=False):
                for term, definition in GLOSSARY_TERMS.items():
                    st.markdown(
                        f'<div class="tr-glossary-item"><strong>{html.escape(term)}:</strong> {html.escape(definition)}</div>',
                        unsafe_allow_html=True,
                    )
            st.markdown(
                '<div style="font-size:0.73rem;color:#475569;line-height:1.55;margin-top:0.5rem;">'
                "<strong>Mode:</strong> Offline Artifact Replay<br>"
                "<strong>Run:</strong> 1,200 T4 evals (<code>7108cfe</code>)<br>"
                "<strong>Policy:</strong> Phase 5E frozen<br>"
                "<strong>Status:</strong> Exploratory · <code>human_verified=false</code><br>"
                "<strong>Addendum:</strong> Phase 8B tie-aware RC"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="font-size:0.75rem;color:#475569;line-height:1.55;">'
                "<strong>Demo mode:</strong> Real saved examples (offline)<br>"
                "<strong>Scope:</strong> 1,200 completed tests<br>"
                "<strong>Note:</strong> Research prototype — not a guaranteed truth checker."
                "</div>",
                unsafe_allow_html=True,
            )

    try:
        data = _cached_load_data()
    except ArtifactLoadError as exc:
        st.error(f"Could not load TrustRAG experimental artifacts: {exc}")
        st.info("Verify you launched Streamlit from the repository root and all Phase 7 files exist in `experiments/artifacts/`.")
        return
    except Exception as exc:
        st.error(f"Unexpected error initializing dashboard ({exc.__class__.__name__}): {exc}")
        return

    page_map = RESEARCH_PAGES if is_research else SIMPLE_PAGES
    try:
        page_map[selected_page](data)
    except Exception as exc:
        st.error(f"Error rendering page '{selected_page}' ({exc.__class__.__name__}): {exc}")


if __name__ == "__main__":
    main()
