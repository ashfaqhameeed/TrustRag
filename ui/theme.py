"""Restrained, accessible academic design system & Plotly theme for TrustRAG UI."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go

# Colorblind-safe scientific palette (Okabe–Ito inspired, restrained saturation)
CONFIG_COLORS: dict[str, str] = {
    "C1_conventional_rag": "#64748B",            # Slate
    "C2_prompt_abstention_rag": "#D97706",       # Amber
    "C3_trustrag_full": "#0F766E",               # Deep Teal (Primary TrustRAG)
    "C4_no_evidence_sufficiency": "#2563EB",     # Royal Blue
    "C5_no_claim_verification": "#9333EA",       # Violet
    "C6_no_contradiction_detection": "#DC2626",  # Crimson
}

STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    # status: (bg_hex, text_hex, readable_label)
    "ANSWER": ("#DCFCE7", "#166534", "Answer"),
    "ANSWER_WITH_CAUTION": ("#FEF3C7", "#92400E", "Answer (Caution)"),
    "REFUSE_INSUFFICIENT_EVIDENCE": ("#E0E7FF", "#3730A3", "Refuse · Insufficient"),
    "REFUSE_CONFLICTING_SOURCES": ("#FEE2E2", "#991B1B", "Refuse · Conflict"),
}

SIMPLE_STATUS_STYLE: dict[str, tuple[str, str, str, str]] = {
    # status: (bg_hex, text_hex, icon, plain_english_label)
    "ANSWER": ("#DCFCE7", "#166534", "✅", "Answer available"),
    "ANSWER_WITH_CAUTION": ("#FEF3C7", "#92400E", "⚠️", "Answer with caution"),
    "REFUSE_INSUFFICIENT_EVIDENCE": ("#E0E7FF", "#3730A3", "❓", "Not enough information"),
    "REFUSE_CONFLICTING_SOURCES": ("#FEE2E2", "#991B1B", "⚔️", "Conflicting information detected"),
}

CONDITION_COLORS: dict[str, str] = {
    "complete": "#0F766E",
    "partial": "#D97706",
    "missing": "#6366F1",
    "contradictory": "#DC2626",
}

PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
        "autoScale2d",
        "toggleSpikelines",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
    ],
}

RESEARCH_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
  }
  .stApp {
    background-color: #F8FAFC;
  }
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
  }
  section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 0.34rem 0.5rem;
    border-radius: 7px;
    margin-bottom: 0.12rem;
    font-size: 0.88rem;
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: #F1F5F9;
  }
  .tr-hero {
    background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
    color: #F8FAFC;
    padding: 1.45rem 1.75rem;
    border-radius: 12px;
    margin-bottom: 1.05rem;
    border: 1px solid #1E293B;
  }
  .tr-hero h1 {
    color: #FFFFFF !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    margin: 0 0 0.38rem 0 !important;
    line-height: 1.25 !important;
  }
  .tr-hero p {
    color: #CBD5E1;
    font-size: 0.94rem;
    margin: 0;
    line-height: 1.5;
  }
  .tr-kpi {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    min-height: 108px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .tr-kpi-label {
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: #64748B;
    margin-bottom: 0.25rem;
    line-height: 1.25;
  }
  .tr-kpi-val {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0F172A;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.25;
    word-break: normal;
  }
  .tr-kpi-sub {
    font-size: 0.74rem;
    color: #475569;
    margin-top: 0.25rem;
    line-height: 1.3;
  }
  .tr-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .tr-card-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 0.4rem;
  }
  .tr-banner-warn {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    color: #78350F;
    padding: 0.65rem 0.95rem;
    border-radius: 6px;
    font-size: 0.84rem;
    line-height: 1.45;
    margin-bottom: 1rem;
  }
  .tr-banner-info {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0F766E;
    color: #134E4A;
    padding: 0.65rem 0.95rem;
    border-radius: 6px;
    font-size: 0.84rem;
    line-height: 1.45;
    margin-bottom: 1rem;
  }
  .tr-badge {
    display: inline-block;
    padding: 0.17rem 0.55rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }
  .tr-mono {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.81rem;
  }
  .tr-passage {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.72rem 0.92rem;
    margin-bottom: 0.55rem;
    font-size: 0.87rem;
    line-height: 1.48;
  }
  .tr-small-note {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.35rem;
    line-height: 1.4;
  }
  .tr-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    padding: 0.85rem 0.6rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    margin-bottom: 0.95rem;
    justify-content: center;
  }
  .tr-flow-node {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0F766E;
    border-radius: 8px;
    padding: 0.52rem 0.72rem;
    min-width: 122px;
    text-align: center;
    font-size: 0.76rem;
    line-height: 1.3;
  }
  .tr-flow-node strong {
    display: block;
    color: #0F172A;
    font-size: 0.79rem;
    margin-bottom: 0.14rem;
  }
  .tr-flow-node span {
    color: #475569;
    font-size: 0.70rem;
  }
  .tr-flow-node.node-slate { border-top-color: #64748B; }
  .tr-flow-node.node-blue { border-top-color: #2563EB; }
  .tr-flow-node.node-amber { border-top-color: #D97706; }
  .tr-flow-node.node-red { border-top-color: #DC2626; }
  .tr-flow-arrow {
    color: #94A3B8;
    font-weight: 700;
    font-size: 0.95rem;
    user-select: none;
  }
  /* Simple Mode friendly components (shares typography & accessible palette) */
  .tr-simple-hero {
    background: linear-gradient(135deg, #0F766E 0%, #0F172A 100%);
    color: #FFFFFF;
    padding: 2.1rem 2.2rem;
    border-radius: 14px;
    margin-bottom: 1.15rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
  }
  .tr-simple-eyebrow {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #99F6E4;
    margin-bottom: 0.5rem;
  }
  .tr-simple-hero h1 {
    color: #FFFFFF !important;
    font-size: 2.15rem !important;
    font-weight: 700 !important;
    margin: 0 0 0.65rem 0 !important;
    line-height: 1.18 !important;
  }
  .tr-simple-hero p {
    color: #E2E8F0;
    font-size: 1.03rem;
    line-height: 1.55;
    max-width: 780px;
    margin: 0;
  }
  .tr-simple-step {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 0.65rem;
    justify-content: center;
    margin: 0.6rem 0 1.0rem 0;
  }
  .tr-simple-step-box {
    flex: 1 1 160px;
    max-width: 220px;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 4px solid #0F766E;
    border-radius: 12px;
    padding: 0.9rem 0.95rem;
    text-align: center;
  }
  .tr-simple-step-box .tr-step-icon {
    font-size: 1.5rem;
    margin-bottom: 0.3rem;
  }
  .tr-simple-step-box strong {
    display: block;
    font-size: 0.94rem;
    color: #0F172A;
    margin-bottom: 0.25rem;
  }
  .tr-simple-step-box span {
    font-size: 0.82rem;
    color: #475569;
    line-height: 1.4;
  }
  .tr-simple-stat {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    min-height: 126px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }
  .tr-simple-stat-num {
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F766E;
    line-height: 1.15;
  }
  .tr-simple-stat-num.warn { color: #D97706; }
  .tr-simple-stat-num.muted { color: #475569; }
  .tr-simple-stat-label {
    font-size: 0.9rem;
    font-weight: 600;
    color: #0F172A;
    margin-top: 0.25rem;
  }
  .tr-simple-stat-desc {
    font-size: 0.80rem;
    color: #475569;
    line-height: 1.4;
    margin-top: 0.2rem;
  }
  .tr-mode-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: #CCFBF1;
    color: #115E59;
    margin-bottom: 0.45rem;
  }
  .tr-mode-pill.research {
    background: #E0E7FF;
    color: #3730A3;
  }
  .tr-simple-badge {
    display: inline-block;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    line-height: 1.25;
  }
  .tr-glossary-item {
    border-bottom: 1px solid #E2E8F0;
    padding: 0.42rem 0;
    font-size: 0.80rem;
    line-height: 1.42;
  }
  .tr-glossary-item strong {
    color: #0F172A;
  }
  .tr-scenario-tag {
    display: inline-block;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-left: 0.35rem;
  }
  .tr-scenario-tag.ok { background: #DCFCE7; color: #166534; }
  .tr-scenario-tag.mistake { background: #FEE2E2; color: #991B1B; }
  /* Responsive chart wrapper: HTML title never clips or collides with Plotly toolbar */
  .tr-chart-title {
    font-size: 0.90rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.32;
    background: #FFFFFF;
    padding: 0.72rem 0.9rem 0.15rem 0.9rem;
    margin: 0.35rem 0 0 0;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    border: 1px solid #E2E8F0;
    border-bottom: none;
    overflow-wrap: anywhere;
  }
  [data-testid="stPlotlyChart"] {
    width: 100% !important;
    max-width: 100% !important;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: none;
    border-bottom-left-radius: 10px;
    border-bottom-right-radius: 10px;
    padding: 0 0.2rem 0.2rem 0.2rem;
    margin-bottom: 0.85rem;
    overflow: hidden;
  }
  [data-testid="stPlotlyChart"] .js-plotly-plot,
  [data-testid="stPlotlyChart"] .plotly,
  [data-testid="stPlotlyChart"] .plot-container {
    width: 100% !important;
    max-width: 100% !important;
  }
  .stDataFrame {
    max-width: 100% !important;
    overflow-x: auto !important;
  }
  @media (min-width: 769px) {
    .js-plotly-plot .plotly .modebar-container {
      top: -4px !important;
      right: 4px !important;
      opacity: 0.52;
      transition: opacity 0.15s ease;
    }
    .js-plotly-plot:hover .plotly .modebar-container {
      opacity: 1;
    }
  }
  @media (max-width: 768px) {
    html, body, .stApp {
      overflow-x: hidden !important;
      max-width: 100vw !important;
    }
    .block-container {
      padding-left: 0.75rem !important;
      padding-right: 0.75rem !important;
      padding-top: 1.0rem !important;
      padding-bottom: 1.8rem !important;
    }
    /* Hide floating Plotly toolbar on narrow/touch screens so it never obscures bars or labels */
    .js-plotly-plot .plotly .modebar-container {
      display: none !important;
    }
    .tr-chart-title {
      font-size: 0.84rem;
      padding: 0.62rem 0.65rem 0.12rem 0.65rem;
    }
    .tr-hero, .tr-simple-hero {
      padding: 1.15rem 1.05rem;
      border-radius: 10px;
    }
    .tr-hero h1 { font-size: 1.24rem !important; }
    .tr-simple-hero h1 { font-size: 1.48rem !important; }
    .tr-hero p, .tr-simple-hero p { font-size: 0.89rem; }
    .tr-kpi, .tr-simple-stat {
      min-height: auto;
      padding: 0.75rem 0.85rem;
      margin-bottom: 0.4rem;
    }
    .tr-kpi-val { font-size: 1.12rem; }
    .tr-simple-stat-num { font-size: 1.48rem; }
    .tr-card, .tr-passage, .tr-banner-info, .tr-banner-warn {
      padding: 0.72rem 0.8rem;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .tr-badge, .tr-simple-badge {
      white-space: normal;
      overflow-wrap: anywhere;
    }
    .tr-mono {
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .tr-flow {
      padding: 0.6rem;
    }
    .tr-flow-arrow { display: none; }
    .tr-flow-node, .tr-simple-step-box {
      flex: 1 1 100%;
      max-width: 100%;
      min-width: 0;
    }
  }
  @media (max-width: 480px) {
    .block-container {
      padding-left: 0.5rem !important;
      padding-right: 0.5rem !important;
    }
    .tr-simple-hero h1 { font-size: 1.32rem !important; }
    .tr-hero h1 { font-size: 1.14rem !important; }
    .tr-chart-title { font-size: 0.80rem; }
  }
</style>
"""


def status_badge_html(status: str) -> str:
    bg, fg, label = STATUS_STYLE.get(status, ("#F1F5F9", "#334155", status))
    return (
        f'<span class="tr-badge" title="Raw status: {html.escape(status)}" '
        f'style="background:{bg};color:{fg};">{html.escape(label)}</span>'
    )


def simple_status_badge_html(status: str) -> str:
    bg, fg, icon, label = SIMPLE_STATUS_STYLE.get(status, ("#F1F5F9", "#334155", "ℹ️", status))
    return (
        f'<span class="tr-simple-badge" style="background:{bg};color:{fg};">'
        f"{icon} {html.escape(label)}</span>"
    )


def simple_stat_card_html(number: str, label: str, description: str, tone: str = "teal") -> str:
    cls = "tr-simple-stat-num" + (f" {tone}" if tone in {"warn", "muted"} else "")
    return (
        f'<div class="tr-simple-stat">'
        f'<div class="{cls}">{html.escape(number)}</div>'
        f'<div class="tr-simple-stat-label">{html.escape(label)}</div>'
        f'<div class="tr-simple-stat-desc">{html.escape(description)}</div>'
        f"</div>"
    )


def simple_flow_diagram_html() -> str:
    """Friendly 4-step diagram explaining how TrustRAG checks evidence before answering."""
    return (
        '<div class="tr-simple-step" role="img" aria-label="How TrustRAG checks evidence in four steps">'
        '<div class="tr-simple-step-box" style="border-top-color:#64748B;">'
        '<div class="tr-step-icon">📄</div>'
        '<strong>1. Read the question &amp; notes</strong>'
        '<span>Checks the provided notes — though the model may still recall facts learned during training.</span>'
        '</div>'
        '<div class="tr-simple-step-box" style="border-top-color:#DC2626;">'
        '<div class="tr-step-icon">⚖️</div>'
        '<strong>2. Check for disagreements</strong>'
        '<span>Compares sources against each other to spot conflicting claims.</span>'
        '</div>'
        '<div class="tr-simple-step-box" style="border-top-color:#2563EB;">'
        '<div class="tr-step-icon">🔎</div>'
        '<strong>3. Verify the draft answer</strong>'
        '<span>Drafts an answer and checks if every sentence and reference actually matches.</span>'
        '</div>'
        '<div class="tr-simple-step-box" style="border-top-color:#0F766E;">'
        '<div class="tr-step-icon">🚦</div>'
        '<strong>4. Answer or hold back</strong>'
        '<span>Shares supported answers, adds a caution, or admits when info is missing or conflicted.</span>'
        '</div>'
        '</div>'
    )


def kpi_card_html(label: str, value: str, subtitle: str = "") -> str:
    sub = f'<div class="tr-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    return (
        f'<div class="tr-kpi">'
        f'<div class="tr-kpi-label">{html.escape(label)}</div>'
        f'<div class="tr-kpi-val">{html.escape(value)}</div>'
        f'{sub}'
        f'</div>'
    )


def architecture_diagram_html() -> str:
    """Responsive HTML flow diagram mirroring the actual TrustRAG controlled pipeline."""
    return (
        '<div class="tr-flow" role="img" aria-label="TrustRAG Pipeline Architecture Diagram">'
        '<div class="tr-flow-node node-slate"><strong>1. Input Isolation</strong><span>Drop labels · opaque IDs<br>[c1], [c2], [c3]</span></div>'
        '<div class="tr-flow-arrow">→</div>'
        '<div class="tr-flow-node node-blue"><strong>2. Pre-Gen & Conflict</strong><span>Soft sufficiency (norm)<br>Bidirectional NLI (min)</span></div>'
        '<div class="tr-flow-arrow">→</div>'
        '<div class="tr-flow-node"><strong>3. Shared Generator</strong><span>Qwen2.5-1.5B FP16<br>temp=0.0 · seed=42</span></div>'
        '<div class="tr-flow-arrow">→</div>'
        '<div class="tr-flow-node node-amber"><strong>4. Claim & Citations</strong><span>Atomic claim NLI<br>Citation entailment</span></div>'
        '<div class="tr-flow-arrow">→</div>'
        '<div class="tr-flow-node node-red"><strong>5. Risk & Temp.</strong><span>0.25/0.35/0.25/0.15<br>Override 0.55 · T scale</span></div>'
        '<div class="tr-flow-arrow">→</div>'
        '<div class="tr-flow-node"><strong>6. Tiered Decision</strong><span>Answer / Caution /<br>Refuse (thr = 0.30)</span></div>'
        '</div>'
    )


def apply_research_theme(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 390,
    yaxis_title: str | None = None,
    xaxis_title: str | None = None,
    show_legend: bool = True,
    bottom_margin: int | None = None,
) -> go.Figure:
    """Apply responsive, overlap-free Plotly layout tuned for both mobile (360px+) and desktop.

    When paired with ``render_responsive_chart(fig)``, the title is rendered as a
    naturally wrapping HTML heading directly above the chart container so neither
    narrow screens nor Plotly's hover toolbar can clip or overlap it.
    """
    has_x_title = bool(xaxis_title)
    if bottom_margin is None:
        if show_legend:
            eff_bottom = 112 if has_x_title else 96
        else:
            eff_bottom = 60 if has_x_title else 44
    else:
        eff_bottom = max(bottom_margin, 96 if show_legend else 44)

    # Reserve extra height when legend sits below so the plot area never squishes on mobile
    eff_height = height + (30 if show_legend else 0)
    legend_y = -0.36 if has_x_title else -0.26

    layout_kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "autosize": True,
        "height": eff_height,
        "margin": {
            "l": 46,
            "r": 16,
            "t": 34,
            "b": eff_bottom,
        },
        "font": {"family": "Inter, -apple-system, Segoe UI, sans-serif", "size": 11.5, "color": "#0F172A"},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "top",
            "y": legend_y,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 10.5},
            "itemwidth": 30,
            "tracegroupgap": 4,
            "bgcolor": "rgba(255,255,255,0)",
        },
        "hoverlabel": {"bgcolor": "#0F172A", "font": {"color": "#FFFFFF", "size": 11.5}},
    }
    if title:
        # Stored in figure layout (also preserved in exports); render_responsive_chart
        # promotes it into a crisp wrapping HTML header above the Plotly container.
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 13, "color": "#0F172A"},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        }
    if xaxis_title:
        layout_kwargs["xaxis_title"] = {"text": xaxis_title, "standoff": 10}
    if yaxis_title:
        layout_kwargs["yaxis_title"] = {"text": yaxis_title, "standoff": 8}
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor="#CBD5E1",
        zerolinecolor="#E2E8F0",
        automargin=True,
        tickfont={"size": 10.5},
    )
    fig.update_yaxes(
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        automargin=True,
        tickfont={"size": 10.5},
    )
    return fig


def render_responsive_chart(st_module: Any, fig: go.Figure) -> None:
    """Render Plotly figure with a wrapping HTML title outside the SVG/toolbar box."""
    raw_title = ""
    if fig.layout.title and fig.layout.title.text:
        raw_title = str(fig.layout.title.text).strip()

    if raw_title:
        st_module.markdown(
            f'<div class="tr-chart-title">{html.escape(raw_title)}</div>',
            unsafe_allow_html=True,
        )
        # Clear title on the rendered copy so Plotly never clips or collides with its modebar
        display_fig = go.Figure(fig)
        display_fig.update_layout(title=None, margin={**(fig.layout.margin.to_plotly_json() or {}), "t": 26})
    else:
        display_fig = fig

    st_module.plotly_chart(display_fig, use_container_width=True, config=PLOTLY_CONFIG)
