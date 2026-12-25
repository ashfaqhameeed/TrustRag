"""Restrained, accessible academic design system & Plotly theme for TrustRAG UI."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go

# Colorblind-safe scientific palette (Okabe–Ito inspired, restrained saturation)
CONFIG_COLORS: dict[str, str] = {
    "C1_conventional_rag": "#64748B",           # Slate
    "C2_prompt_abstention_rag": "#D97706",      # Amber
    "C3_trustrag_full": "#0F766E",              # Deep Teal (Primary TrustRAG)
    "C4_no_evidence_sufficiency": "#2563EB",    # Royal Blue
    "C5_no_claim_verification": "#9333EA",      # Violet
    "C6_no_contradiction_detection": "#DC2626", # Crimson
}

STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    # status: (bg_hex, text_hex, short_label)
    "ANSWER": ("#DCFCE7", "#166534", "ANSWER"),
    "ANSWER_WITH_CAUTION": ("#FEF3C7", "#92400E", "CAUTION"),
    "REFUSE_INSUFFICIENT_EVIDENCE": ("#E0E7FF", "#3730A3", "REFUSE · INSUFF."),
    "REFUSE_CONFLICTING_SOURCES": ("#FEE2E2", "#991B1B", "REFUSE · CONFLICT"),
}

CONDITION_COLORS: dict[str, str] = {
    "complete": "#0F766E",
    "partial": "#D97706",
    "missing": "#6366F1",
    "contradictory": "#DC2626",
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
  section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
  }
  .tr-hero {
    background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
    color: #F8FAFC;
    padding: 1.5rem 1.75rem;
    border-radius: 12px;
    margin-bottom: 1.25rem;
    border: 1px solid #1E293B;
  }
  .tr-hero h1 {
    color: #FFFFFF !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    margin: 0 0 0.4rem 0 !important;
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
    padding: 0.95rem 1.1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    height: 100%;
  }
  .tr-kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.25rem;
  }
  .tr-kpi-val {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.2;
  }
  .tr-kpi-sub {
    font-size: 0.75rem;
    color: #475569;
    margin-top: 0.2rem;
  }
  .tr-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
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
    margin-bottom: 1rem;
  }
  .tr-badge {
    display: inline-block;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    font-family: 'IBM Plex Mono', monospace;
  }
  .tr-mono {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
  }
  .tr-passage {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    line-height: 1.48;
  }
  .tr-small-note {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.35rem;
  }
</style>
"""


def status_badge_html(status: str) -> str:
    bg, fg, label = STATUS_STYLE.get(status, ("#F1F5F9", "#334155", status))
    return f'<span class="tr-badge" style="background:{bg};color:{fg};">{html.escape(label)}</span>'


def kpi_card_html(label: str, value: str, subtitle: str = "") -> str:
    sub = f'<div class="tr-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    return (
        f'<div class="tr-kpi">'
        f'<div class="tr-kpi-label">{html.escape(label)}</div>'
        f'<div class="tr-kpi-val">{html.escape(value)}</div>'
        f'{sub}'
        f'</div>'
    )


def apply_research_theme(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 380,
    yaxis_title: str | None = None,
    xaxis_title: str | None = None,
) -> go.Figure:
    """Apply clean, consistent publication-style Plotly styling."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "height": height,
        "margin": {"l": 50, "r": 24, "t": 46 if title else 24, "b": 48},
        "font": {"family": "Inter, -apple-system, Segoe UI, sans-serif", "size": 12, "color": "#0F172A"},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 11},
        },
        "hoverlabel": {"bgcolor": "#0F172A", "font": {"color": "#FFFFFF", "size": 12}},
    }
    if title:
        layout_kwargs["title"] = {"text": title, "font": {"size": 14, "color": "#0F172A"}, "x": 0.01}
    if xaxis_title:
        layout_kwargs["xaxis_title"] = xaxis_title
    if yaxis_title:
        layout_kwargs["yaxis_title"] = yaxis_title
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", zerolinecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1", zerolinecolor="#CBD5E1")
    return fig
