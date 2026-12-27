"""Build compact, publication-quality academic PDF for TrustRAG (Phase 10B).

Features:
- Automatic two-pass ReportLab Table of Contents with accurate page numbers
  and clickable internal bookmark links.
- Zero unnecessary forced page breaks (natural balanced flow, ~15-18 pages).
- Full untruncated 30-case failure-analysis table with repeatRows=1.
- Human-readable status labels (with technical status mapping in Appendix A).
- Exact equations, Phase 10B tie-aware bootstrap CIs, 10/16 native abstention
  reconciliation, cross-platform commands & dependency disclosures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

REPO_ROOT = Path(__file__).resolve().parents[1]
ART = REPO_ROOT / "experiments/artifacts"
FIG = REPO_ROOT / "docs/research/figures"
OUT_PDF = REPO_ROOT / "docs/research/TrustRAG_Research_Report.pdf"

TEAL = colors.HexColor("#0F766E")
SLATE = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F8FAFC")
TEAL_BG = colors.HexColor("#F0FDFA")
WARN_BG = colors.HexColor("#FFFBEB")
WARN_BORDER = colors.HexColor("#D97706")
RULE = colors.HexColor("#CBD5E1")

CFG_ORDER = [
    "C1_conventional_rag",
    "C2_prompt_abstention_rag",
    "C3_trustrag_full",
    "C4_no_evidence_sufficiency",
    "C5_no_claim_verification",
    "C6_no_contradiction_detection",
]
CFG_SHORT = {
    "C1_conventional_rag": "C1",
    "C2_prompt_abstention_rag": "C2",
    "C3_trustrag_full": "C3",
    "C4_no_evidence_sufficiency": "C4",
    "C5_no_claim_verification": "C5",
    "C6_no_contradiction_detection": "C6",
}
READABLE_STATUS = {
    "ANSWER": "Answer",
    "ANSWER_WITH_CAUTION": "Answer (Caution)",
    "REFUSE_INSUFFICIENT_EVIDENCE": "Refuse: Insufficient",
    "REFUSE_CONFLICTING_SOURCES": "Refuse: Conflict",
}


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            pnum = self._pageNumber
            if pnum > 1:
                self.saveState()
                w, h = LETTER
                self.setStrokeColor(RULE)
                self.setLineWidth(0.5)
                self.line(0.68 * inch, h - 0.50 * inch, w - 0.68 * inch, h - 0.50 * inch)
                self.setFont("Helvetica", 7.6)
                self.setFillColor(MUTED)
                self.drawString(0.68 * inch, h - 0.42 * inch, "TrustRAG Research Report  ·  Hameed Ashfaq")
                self.drawRightString(w - 0.68 * inch, h - 0.42 * inch, "Independent Exploratory Technical Report (v1.0 · Phase 11A)")
                self.line(0.68 * inch, 0.50 * inch, w - 0.68 * inch, 0.50 * inch)
                self.drawString(0.68 * inch, 0.37 * inch, "human_verified=false · confirmatory=false · automated rubric proxies")
                self.drawRightString(w - 0.68 * inch, 0.37 * inch, f"Page {pnum} of {total}")
                self.restoreState()
            super().showPage()
        super().save()


class TrustRAGDocTemplate(BaseDocTemplate):
    """Captures heading bookmarks into an automatic clickable TableOfContents."""

    def __init__(self, filename: str, **kw: Any) -> None:
        super().__init__(filename, **kw)
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates([PageTemplate(id="main", frames=[frame])])

    def afterFlowable(self, flowable: Any) -> None:
        if isinstance(flowable, Paragraph) and flowable.style.name == "H1Section":
            text = flowable.getPlainText()
            key = f"sec_{abs(hash(text)) % 10_000_000}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=0, closed=False)
            self.notify("TOCEntry", (0, text, self.page, key))


def _esc(val: Any) -> str:
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "eyebrow": ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=7.8, leading=10, textColor=TEAL, spaceAfter=8),
        "title": ParagraphStyle("TitleCustom", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.5, leading=22, textColor=SLATE, alignment=TA_LEFT, spaceAfter=7),
        "subtitle": ParagraphStyle("SubtitleCustom", parent=base["Normal"], fontName="Helvetica", fontSize=10.0, leading=14, textColor=TEAL, spaceAfter=9),
        "meta": ParagraphStyle("Meta", parent=base["Normal"], fontName="Helvetica", fontSize=8.4, leading=12.4, textColor=MUTED, spaceAfter=5),
        "h1": ParagraphStyle("H1Section", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=11.6, leading=15, textColor=SLATE, spaceBefore=10, spaceAfter=3.5, keepWithNext=True),
        "h2": ParagraphStyle("H2Section", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=9.6, leading=12.5, textColor=TEAL, spaceBefore=6, spaceAfter=2.5, keepWithNext=True),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontName="Times-Roman", fontSize=9.15, leading=12.3, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=4.5),
        "bullet": ParagraphStyle("Bullet", parent=base["Normal"], fontName="Times-Roman", fontSize=8.85, leading=11.8, textColor=SLATE, leftIndent=12, firstLineIndent=-7, spaceAfter=2.6),
        "caption": ParagraphStyle("Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.6, leading=9.8, textColor=MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=6),
        "callout": ParagraphStyle("Callout", parent=base["Normal"], fontName="Helvetica", fontSize=8.0, leading=11.2, textColor=SLATE),
        "code": ParagraphStyle("Code", parent=base["Normal"], fontName="Courier", fontSize=7.2, leading=9.6, textColor=SLATE, backColor=LIGHT_BG, borderPadding=4, spaceBefore=2, spaceAfter=4),
        "th": ParagraphStyle("TH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=6.9, leading=8.5, textColor=colors.white, alignment=TA_CENTER),
        "td": ParagraphStyle("TD", parent=base["Normal"], fontName="Helvetica", fontSize=6.8, leading=8.4, textColor=SLATE, alignment=TA_CENTER),
        "td_left": ParagraphStyle("TDL", parent=base["Normal"], fontName="Helvetica", fontSize=6.7, leading=8.4, textColor=SLATE, alignment=TA_LEFT),
        "ref": ParagraphStyle("Ref", parent=base["Normal"], fontName="Times-Roman", fontSize=7.75, leading=9.3, textColor=SLATE, leftIndent=14, firstLineIndent=-14, spaceAfter=1.2),
        "mono": ParagraphStyle("Mono", parent=base["Normal"], fontName="Courier", fontSize=6.3, leading=8.0, textColor=SLATE),
        "toc": ParagraphStyle("TOCLevel0", fontName="Helvetica", fontSize=7.8, leading=9.3, textColor=SLATE, spaceBefore=0.2, spaceAfter=0.2),
    }


def _callout(text: str, st: dict[str, ParagraphStyle], *, warn: bool = False) -> Table:
    bg = WARN_BG if warn else TEAL_BG
    bd = WARN_BORDER if warn else TEAL
    tbl = Table([[Paragraph(text, st["callout"])]], colWidths=[7.14 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 2.8, bd),
                ("BOX", (0, 0), (-1, -1), 0.45, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8.5),
            ]
        )
    )
    return tbl


def _styled_table(rows: list[list[Any]], col_widths: list[float], *, pad_v: float = 3.0) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1, splitByRow=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SLATE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.3, RULE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), pad_v),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
            ]
        )
    )
    return t


def _fig_block(filename: str, caption: str, st: dict[str, ParagraphStyle], width_in: float = 6.25) -> KeepTogether:
    img_path = FIG / filename
    img = Image(str(img_path))
    ratio = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width_in * inch
    img.drawHeight = width_in * ratio * inch
    return KeepTogether([Spacer(1, 3), img, Paragraph(caption, st["caption"])])


def build_pdf() -> int:
    metrics = json.loads((ART / "phase7_metrics_summary.json").read_text(encoding="utf-8"))
    boot = json.loads((ART / "phase7_bootstrap_cis.json").read_text(encoding="utf-8"))
    addendum = json.loads((ART / "phase8b_statistical_addendum.json").read_text(encoding="utf-8"))
    p10b = json.loads((ART / "phase10b_tie_aware_bootstrap_addendum.json").read_text(encoding="utf-8"))
    p9c = json.loads((ART / "phase9c_metrics_summary.json").read_text(encoding="utf-8"))
    p11a = json.loads((ART / "phase11a_posthoc_statistical_addendum.json").read_text(encoding="utf-8"))
    custom = json.loads((ART / "phase9a_custom_query_result.json").read_text(encoding="utf-8"))
    with (ART / "phase7_failure_analysis_30.csv").open(encoding="utf-8") as fh:
        failures = list(csv.DictReader(fh))

    st = _styles()
    doc = TrustRAGDocTemplate(
        str(OUT_PDF),
        pagesize=LETTER,
        leftMargin=0.68 * inch,
        rightMargin=0.68 * inch,
        topMargin=0.64 * inch,
        bottomMargin=0.64 * inch,
        title="TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation",
        author="Hameed Ashfaq",
    )

    story: list[Any] = []

    # ---- TITLE PAGE + COMPACT ABSTRACT (~260 words) ----
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("INDEPENDENT EXPLORATORY TECHNICAL REPORT  ·  DECEMBER 2026  ·  V1.0 (PHASE 11A)", st["eyebrow"]))
    story.append(Paragraph(
        "TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation",
        st["title"],
    ))
    story.append(Paragraph("Empirical Ablations, Tie-Aware Risk–Coverage, Balanced Decision Accuracy &amp; End-to-End Transfer Audit", st["subtitle"]))
    story.append(Table([[""]], colWidths=[7.14 * inch], style=[("LINEABOVE", (0, 0), (-1, 0), 2.0, TEAL)]))
    story.append(Spacer(1, 7))
    story.append(Paragraph(
        "<b>Author:</b> Hameed Ashfaq &nbsp;|&nbsp; <b>Status:</b> Independent, Exploratory, Not Peer-Reviewed &nbsp;|&nbsp; "
        "<b>Baseline Commit:</b> <font name='Courier'>c134d1c</font><br/>"
        "<b>Phase 7 Controlled Run:</b> 1,200 Tesla T4 evals (<font name='Courier'>7108cfe</font>) &nbsp;|&nbsp; "
        "<b>Phase 9A E2E Demo:</b> 17 Tesla T4 runs (<font name='Courier'>a5cc2a1</font>) &nbsp;|&nbsp; "
        "<b>Integrity:</b> 44 SHA-256 hashes · 121 passing tests",
        st["meta"],
    ))
    story.append(Spacer(1, 6))
    story.append(_callout(
        "<b>AI-Assistance &amp; Research Integrity Disclosure:</b> Independent, exploratory, AI-assisted research — not peer-reviewed, "
        "with no institutional affiliation, supervisor, or university endorsement claimed. AI assistants contributed to software "
        "implementation, benchmark drafting and reconciliation, automated rubric-proxy scoring, failure triage notes, figure generation, "
        "and manuscript editing under the author's direction. All metrics come from genuine non-mock Google Colab Tesla T4 artifacts. "
        "Raw Phase 7 JSONL retains <font name='Courier'>factual_correct=null</font> and "
        "<font name='Courier'>evidence_supported_correct=null</font>; correctness and calibration figures use automated rubric-alias "
        "proxies (<font name='Courier'>human_verified=false</font>, <font name='Courier'>confirmatory=false</font>).",
        st,
        warn=True,
    ))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Abstract", ParagraphStyle("AbsTitle", fontName="Helvetica-Bold", fontSize=11.0, textColor=SLATE, spaceAfter=4)))
    story.append(Paragraph(
        "Retrieval-Augmented Generation (RAG) reduces reliance on parametric memory, yet compact frozen language models frequently "
        "answer when retrieved context is incomplete, missing decisive facts, or contradictory. <b>TrustRAG</b> presents a controlled, "
        "reproducible empirical evaluation of established verification and abstention techniques — hybrid retrieval, Reciprocal Rank "
        "Fusion (RRF), Natural Language Inference (NLI) checking, contradiction detection, and temperature scaling — without claiming "
        "them as novel inventions.",
        st["body"],
    ))
    story.append(Paragraph(
        "We evaluated <b>six configurations (C1–C6)</b> on <b>50 unique questions across 200 paired evidence scenarios</b> "
        "(<i>complete</i>, <i>partial</i>, <i>missing</i>, <i>contradictory</i>; <b>1,200</b> genuine Tesla T4 runs using "
        "Qwen/Qwen2.5-1.5B-Instruct FP16 and MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli). Using <b>10,000-resample "
        "paired question-group bootstrap 95% confidence intervals</b> and tie-aware risk–coverage addenda (Phase 8B / 10B), full "
        "TrustRAG (C3) improved Refusal F1 from 0.125 (C2, AI with prompt-only checks) to <b>0.823</b>, withheld <b>49 of 50 (98%)</b> "
        "contradictory-source answers vs. <b>0 of 50 (0%)</b> for C2, and reduced tie-aware AURC from 0.7372 (constructed binary C2 "
        "score) to <b>0.4775</b> (ΔAURC = −0.2597 [−0.2879, −0.2261]) for +292.5 ms (+16.2%) mean latency. Trade-offs were substantial: "
        "overall coverage fell from 95.0% to <b>42.5%</b>, complete-evidence false refusal reached <b>6 of 50 (12.0%)</b>, lexical "
        "evidence sufficiency (C3 vs. C4) showed <b>null ranking gain</b> (ΔAURC = +0.0046 [−0.0050, +0.0165]), and dev-fitted "
        "temperature sharpening (T = 0.3715) <b>worsened held-out C3 Brier score from 0.2102 (raw) to 0.2406</b> (+0.0304).",
        st["body"],
    ))
    story.append(Paragraph(
        "In a separate <b>qualitative end-to-end demonstration (16 independent Northport queries + 1 custom solar inverter query)</b> "
        "using Hybrid RRF (BAAI/bge-small-en-v1.5 + BM25), coverage dropped to <b>6.25% (1/16)</b>, and <b>three of four supported "
        "end-to-end questions were wrongly refused (75.0% FRR)</b>: two (DEMO01, DEMO03) from unrelated conflicting pairs entering "
        "top-4 retrieval, and one (DEMO04) from false native generator abstention. Across all 16 demos, <b>10 of 16</b> involved "
        "native generator abstention (9 challenging + DEMO04). All uncertainty outputs are <b>model-derived risk scores</b>, not "
        "reliable probabilities of truth. TrustRAG does not eliminate hallucinations, guarantee truth, outperform all existing systems, "
        "or claim production readiness.",
        st["body"],
    ))
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "<b>Keywords:</b> Retrieval-Augmented Generation; Evidence Verification; Uncertainty-Aware Abstention; Contradiction "
        "Detection; Natural Language Inference; Selective Classification; Calibration; Reproducibility.",
        st["meta"],
    ))

    # ---- DEDICATED PAGE 2: CLICKABLE TOC + KEY STUDY SNAPSHOT ----
    story.append(PageBreak())
    story.append(Paragraph("Contents", ParagraphStyle("TOCTitle", fontName="Helvetica-Bold", fontSize=11.5, textColor=SLATE, spaceAfter=5)))
    toc = TableOfContents()
    toc.levelStyles = [st["toc"]]
    toc.dotsMinLevel = 0
    story.append(toc)
    story.append(Spacer(1, 8))
    story.append(_callout(
        "<b>Key Study Snapshot (All Genuine Non-Mock Tesla T4 Runs):</b><br/>"
        "• <b>Controlled Fixed-Context Benchmark (Phase 7):</b> 1,200 evaluations (50 unique questions × 4 paired conditions × 6 configurations); "
        "C3 Refusal F1 = <b>0.823</b> (vs. 0.125 C2), conflict withholding = <b>49/50 (98%)</b> vs. 0/50, tie-aware AURC = <b>0.4775</b> "
        "(vs. 0.7372 C2; Δ = −0.2597 [−0.2879, −0.2261]), coverage = <b>42.5%</b>, complete FRR = <b>12.0%</b> (6/50).<br/>"
        "• <b>Mixed / Negative Controlled Findings:</b> Lexical sufficiency (C3 vs. C4) showed null ranking gain (ΔAURC = +0.0046 [−0.0050, +0.0165]); "
        "dev temperature sharpening (T = 0.3715) <b>worsened held-out C3 Brier 0.2102 → 0.2406</b>.<br/>"
        "• <b>Independent End-to-End Live Demo (Phase 9A / 9C):</b> 16 Northport queries + 1 custom solar inverter query; coverage = <b>6.25% (1/16)</b>, "
        "supported FRR = <b>75.0% (3/4)</b> (DEMO01/DEMO03 off-topic conflict, DEMO04 generator abstention); <b>10/16</b> native generator abstentions overall.",
        st,
    ))
    story.append(PageBreak())

    # ---- NATURAL FLOW: SECTIONS 1–25 + APPENDIX A ----
    story.append(Paragraph("1. Introduction and Problem Statement", st["h1"]))
    story.append(Paragraph(
        "Retrieval-Augmented Generation (RAG) conditions language model outputs on retrieved text passages rather than solely on "
        "parametric weights (Lewis et al., 2020). However, <b>topical retrieval does not guarantee evidence sufficiency or internal "
        "consistency</b>. Practical RAG systems face four distinct regimes: <i>complete</i> supporting evidence, <i>partial</i> "
        "on-topic context omitting the decisive fact, <i>missing</i> evidence containing no answer, and <i>contradictory</i> passages "
        "asserting incompatible values for the same entity and property. Compact frozen models instructed to abstain still struggle "
        "with misleading or conflicting text (Setiawan, 2026; Chen et al., 2026). Conversely, aggressive verification causes "
        "<b>over-refusal</b>, reducing answer coverage. TrustRAG empirically evaluates <i>which</i> mechanisms help under <i>which</i> "
        "conditions and at <i>what</i> trade-off — without claiming existing retrieval, NLI, contradiction, or calibration methods as "
        "novel inventions.",
        st["body"],
    ))

    story.append(Paragraph("2. Research Questions and Pre-Specified Exploratory Hypotheses", st["h1"]))
    story.append(_callout(
        "<b>Primary Research Question:</b> Which verification mechanisms improve RAG reliability under different evidence-quality "
        "conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?",
        st,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Dated Git history confirms <font name='Courier'>RESEARCH_DESIGN.md</font> Section 4 committed <b>H1–H6</b> at "
        "<font name='Courier'>fe90ce5</font> (2026-12-24T00:15:37+05:30, Phase 2A) — before Phase 7 held-out execution and audit "
        "(<font name='Courier'>f3050c5</font>, 2026-12-25T23:47:27+05:30) — with identical wording across "
        "<font name='Courier'>fe90ce5..HEAD</font>. They remain exploratory (<i>not</i> formally preregistered confirmatory studies), "
        "with minor metric/host adaptations noted below:",
        st["body"],
    ))
    for h_txt in [
        "<b>H1 (Prompt vs. Verification under Conflict):</b> Under contradictory evidence, prompt-only checks (C2) still answer frequently while conflict detection (C3 vs. C6) improves refusal/conflict F1. <i>Observed:</i> Supported on controlled test (C2: 0/50 refused; C3: 49/50 withheld; Conflict F1 0.970 case / 0.951 pair).",
        "<b>H2 (Evidence Sufficiency Value):</b> Originally targeted refusal recall on missing/partial and early-abstention latency (C3 vs. C4). <i>Observed:</i> Mixed / not supported on ranking or latency (FRR improved 0.300 → 0.120, tie-aware ΔAURC = +0.0046 [−0.0050, +0.0165]; soft_signal gating skipped early stops).",
        "<b>H3 (Claim Verification):</b> Originally targeted unsupported claim rate and citation correctness (C3 vs. C5). <i>Observed:</i> Supported in this setting (tie-aware ΔAURC = −0.0813 [−0.1289, −0.0303]; citation NLI disabled alongside claim NLI in C5).",
        "<b>H4 (Over-Refusal &amp; Coverage Trade-off):</b> Full TrustRAG (C3) lowers selective risk and AURC vs. C1/C2 at lower coverage. <i>Observed:</i> Supported (cov. 42.5%, complete FRR 12.0%; served proxy-correct answers fell 50 → 44 vs. C2).",
        "<b>H5 (Calibration Quality):</b> Originally targeted both Brier and ECE (C3 vs. raw / ablations). <i>Observed:</i> <b>Not supported on Brier / mixed on ECE</b> (C3 Brier worsened 0.2102 → 0.2406 and C4 scored 0.1882, while C3 ECE improved slightly 0.2949 → 0.2857).",
        "<b>H6 (Compute Cost Trade-off):</b> Originally targeted <b>CPU</b> latency; adapted to Tesla T4 GPU. <i>Observed:</i> +292.5 ms (+16.2%) mean overhead vs. C2 (full 1,200-run local CPU latency not benchmarked).",
    ]:
        story.append(Paragraph(f"• {h_txt}", st["bullet"]))

    story.append(Paragraph("3. Related Work", st["h1"]))
    story.append(Paragraph(
        "Lewis et al. (2020, <i>arXiv:2005.11401</i>) introduced RAG combining parametric generators with dense retrieval. "
        "Setiawan (2026, <b>GRAB-RAG</b>, <i>arXiv:2608.22228</i>) tested small frozen models (3.8B–8B) across supportive, degraded, "
        "missing, and misleading contexts: under abstention prompting, models still <b>answered 41.6% of misleading-context questions</b> "
        "(63% of those answers echoing the planted wrong entity verbatim — note that not every answered misleading question is "
        "automatically erroneous without inspecting entity correctness). Chen, Hua, and Xiao (2026, <b>RINSE</b>, <i>arXiv:2609.37469</i>) "
        "showed topical relevance is insufficient evidence and combined question-aspect coverage, answer-span presence, and small-LLM "
        "collective sufficiency prior to generation. Asai et al. (2023, <i>arXiv:2310.11511</i>) trained Self-RAG reflection tokens; "
        "Min et al. (2023, <i>arXiv:2305.14251</i>) introduced FActScore atomic grounding. Selective classification follows Geifman and "
        "El-Yaniv (2017, <i>arXiv:1705.08500</i>); temperature scaling follows Guo et al. (2017, ICML / PMLR 70). Retrieval and backbone "
        "models build on BM25 (Robertson &amp; Zaragoza, 2009), RRF (Cormack et al., 2009), C-Pack / BGE (Xiao et al., 2024, SIGIR '24), "
        "DeBERTaV3 (He et al., 2021), universal NLI (Laurer et al., 2023), and Qwen2.5 (Qwen Team, 2024).",
        st["body"],
    ))

    story.append(KeepTogether([
        Paragraph("4. System Architecture &amp; Leakage-Isolation Engineering", st["h1"]),
        _fig_block("fig01_architecture.png", "Figure 1. Six-stage controlled TrustRAG verification pipeline with reversible opaque IDs, draft-vs.-served isolation, and separate end-to-end Hybrid RRF retrieval track.", st, width_in=6.5),
    ]))
    story.append(Paragraph(
        "Three core safeguards protect evaluation integrity inside <font name='Courier'>src/trustrag/</font>: "
        "(1) <b>Opaque IDs &amp; Label Stripping:</b> gold fields and passage roles are dropped; model-facing IDs become neutral "
        "<font name='Courier'>[c1]</font>–<font name='Courier'>[c3]</font> with reversible internal mapping. Across 1,200 controlled runs, "
        "<b>no leakage was detected by the implemented checks</b> (0 opaque-ID or served-answer refusal leaks). "
        "(2) <b>Draft vs. Served Isolation:</b> refused runs preserve <font name='Courier'>generated_candidate_text</font> for audit "
        "while serving a standardized refusal message via <font name='Courier'>format_served_answer()</font> and moving citations to "
        "<font name='Courier'>refusal_cited_chunk_ids</font>. "
        "(3) <b>Fail-Closed Mock Guards:</b> mock LLM/NLI clients are rejected outside software tests.",
        st["body"],
    ))

    story.append(Paragraph("5. Retrieval Methodology (Separate End-to-End Track)", st["h1"]))
    story.append(Paragraph(
        "Retrieval is strictly separated from fixed-context C1–C6 ablations. Modules under <font name='Courier'>src/trustrag/retrieval/</font> "
        "implement deterministic chunking with globally unique IDs (<font name='Courier'>{doc_id}_ch{idx:03d}_{global:04d}</font>), "
        "dense retrieval via BAAI/bge-small-en-v1.5 (384-dim L2-normalized vectors, FAISS with exact NumPy fallback), sparse "
        "BM25Okapi (<i>k<sub>1</sub></i>=1.5, <i>b</i>=0.75), <b>Hybrid RRF</b> (<i>k</i>=60; default per Phase 3D dev findings), and "
        "optional cross-encoder/ms-marco-MiniLM-L-6-v2 reranking (OFF in Phase 9A defaults).",
        st["body"],
    ))

    story.append(Paragraph("6. Evidence Sufficiency Assessment", st["h1"]))
    story.append(Paragraph(
        "<font name='Courier'>EvidenceSufficiencyChecker</font> scores normalized lexical question-aspect coverage and answer-span "
        "heuristics (<font name='Courier'>use_lightweight_normalization=True</font>). Interrogative NLI scoring was disabled "
        "(<font name='Courier'>use_nli_sufficiency=False</font>) after Phase 4B/4C failures. Since Phase 5, "
        "<font name='Courier'>gate_mode=\"soft_signal\"</font> feeds continuous risk (<i>1 − score</i>) into composite uncertainty "
        "without prematurely masking downstream verification.",
        st["body"],
    ))

    story.append(Paragraph("7. Atomic Claim and Citation Verification", st["h1"]))
    story.append(Paragraph(
        "<font name='Courier'>extract_atomic_claims()</font> segments non-abstaining drafts into sentence claims attaching trailing "
        "<font name='Courier'>[cN]</font> tags. <font name='Courier'>EvidenceVerifier</font> scores every claim against every "
        "supplied passage via DeBERTa-v3-large NLI (raw uncalibrated scores). On dual-evidence claims (e.g., T001_contradictory), "
        "it logs <b>independent cross-passage maxima</b> (entailment 0.9971 from <i>p2</i>, contradiction 0.9858 from <i>p1</i>, "
        "neutral 0.0029; sum 1.9858 &gt; 1.0) — plotted as grouped bars, never stacked. <font name='Courier'>CitationVerifier</font> "
        "checks existence, lexical relevance, and <b>single-passage NLI entailment</b> (threshold 0.60), meaning an individual citation "
        "can support a claim repeating Source A even when Source B contradicts Source A.",
        st["body"],
    ))

    story.append(Paragraph("8. Bidirectional Contradiction Detection", st["h1"]))
    story.append(Paragraph(
        "<font name='Courier'>ConflictDetector</font> evaluates every unordered passage pair (<i>A, B</i>) in both directions "
        "(<i>A→B, B→A</i>). Exploratory dev selection chose <b>min aggregation</b> — <i>min(P<sub>contra</sub>(A→B), P<sub>contra</sub>(B→A))</i> "
        "— suppressing asymmetric one-way false positives while flagging mutual contradictions (≥ 0.55 activates the conflict override).",
        st["body"],
    ))

    story.append(Paragraph("9. Uncertainty Scoring and Calibration (Exact Implemented Formula)", st["h1"]))
    story.append(Paragraph(
        "<font name='Courier'>CompositeUncertaintyEstimator</font> delegates directly to <font name='Courier'>compute_aggregated_risk()</font> "
        "(<font name='Courier'>src/trustrag/uncertainty/calibration_suite.py</font>) with explicit weights summing to <b>1.00</b>: "
        "<i>evidence_sufficiency</i>=0.25, <i>claim_verification</i>=0.35, <i>contradiction</i>=0.25, <i>citation_validity</i>=0.15 "
        "(missing-citation penalty 0.50 on uncited non-abstaining answers):",
        st["body"],
    ))
    story.append(KeepTogether([Paragraph(
        "r_linear = sum(w_i * s_i) / sum(w_i)  [active signals only]<br/>"
        "if family == 'conflict_override' and s_conflict &gt;= 0.55:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;r_raw = max(r_linear, 0.85 * s_conflict)   # multiplicative scaling, NOT flat 0.85 floor!<br/>"
        "else:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;r_raw = r_linear<br/>"
        "if prompt_abstained:  r_raw = max(r_raw, 0.75)<br/>"
        "p_cal = sigmoid(logit(r_raw) / T);  calibrated_confidence = 1 - p_cal",
        st["code"],
    )]))
    story.append(Paragraph(
        "This multiplicative formula explains why recorded <font name='Courier'>raw_uncertainty</font> values can sit slightly below "
        "0.85 even when overridden: solar inverter (<i>s<sub>conflict</sub></i>=0.9927 → 0.85×0.9927=<b>0.843795</b>), DEMO01 "
        "(0.9966 → <b>0.84711</b>), DEMO03 (0.9990 → <b>0.84915</b>). Thresholds: Answer (risk &lt; 0.20), Answer with Caution "
        "(0.20 ≤ risk &lt; 0.30), Abstain (risk ≥ 0.30). Dev-fitted temperatures (<i>n</i>=50 AI-reviewed dev targets): "
        "<b>C3=0.371535, C4=0.630957, C5=0.630957, C6=3.162278</b>.",
        st["body"],
    ))

    story.append(Paragraph("10. Benchmark Construction &amp; Automated Rubric-Alias Proxy Definitions", st["h1"]))
    story.append(_fig_block("fig02_experimental_design.png", "Figure 2. Development calibration split (64 cases), frozen held-out test matrix (50 × 4 = 200 scenarios), C1–C6 ablations (1,200 runs), and separate Phase 9A end-to-end demo.", st, width_in=6.45))
    story.append(Paragraph(
        "The held-out test benchmark (<font name='Courier'>paired_test_200_v1_2_frozen.jsonl</font>) contains <b>50 unique questions "
        "across 200 paired evidence scenarios</b> (50 each: <i>complete</i>, <i>partial</i>, <i>missing</i>, <i>contradictory</i>). "
        "Phase 6A–6D hardening reduced lexical-overlap spread (0.554 → 0.062), eliminated 35 → 0 gold/synonym leaks in partial/missing "
        "passages, removed detected cue words (0 hits), and applied 14 factual/ambiguity revisions without inspecting test outputs. "
        "Base-question isolation showed <b>no leakage detected by the implemented checks</b>.",
        st["body"],
    ))
    story.append(_callout(
        "<b>Exact Automated Rubric-Alias Proxy Rules &amp; Target-Shift Caveat:</b> Raw Phase 7 records retain "
        "<font name='Courier'>factual_correct=null</font> and <font name='Courier'>evidence_supported_correct=null</font>. In "
        "<font name='Courier'>scripts/analyze_phase7_results.py</font>, <font name='Courier'>rubric_alias_match()</font> strips "
        "inline <font name='Courier'>[cN]</font> tags and balanced outer brackets, then checks word-boundary alias/tolerance matches. "
        "<b>Candidate factual proxy</b> = <font name='Courier'>(not prompt_abstained) and rubric_alias_match(candidate)</font> (n=200/cfg). "
        "<b>Candidate evidence-supported proxy</b> = <font name='Courier'>(condition=='complete') and cand_fact_ok</font> (threshold-free "
        "Brier*, ECE*, AUROC*, AURC*). <b>Unsupported-answer proxy</b> = fraction of served answers failing evidence-supported proxy "
        "(<b>not</b> an independently verified hallucination rate). Because only <font name='Courier'>complete</font>-evidence "
        "answers matching the rubric satisfy this proxy, <b>SelAcc*, AUROC*, and AURC* substantially reflect answerability "
        "discrimination combined with answer matching</b>, and uncertainty outputs are <b>model-derived risk scores</b>, not "
        "reliable probabilities of truth. Crucially, dev calibration fitted <i>T</i> on <b>AI-reviewed</b> dev "
        "targets (n=50), whereas held-out generalization used <b>automated rubric-alias proxies</b> (n=200) — a target-definition shift "
        "that partially confounds dev-vs.-test calibration comparisons.",
        st,
    ))

    story.append(Paragraph("11. Experimental Configurations (C1–C6) &amp; Metric Glossary", st["h1"]))
    cfg_rows = [
        [Paragraph("ID", st["th"]), Paragraph("Configuration", st["th"]), Paragraph("Evid. Suff.", st["th"]), Paragraph("Claim NLI", st["th"]), Paragraph("Conflict Det.", st["th"]), Paragraph("Cit. Check", st["th"]), Paragraph("Score / Temp T", st["th"])],
        [Paragraph("C1", st["td"]), Paragraph("Conventional RAG", st["td_left"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Constructed const. 1.0", st["td"])],
        [Paragraph("C2", st["td"]), Paragraph("AI with prompt-only checks", st["td_left"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Constructed binary 0/1", st["td"])],
        [Paragraph("<b>C3</b>", st["td"]), Paragraph("<b>Full TrustRAG</b>", st["td_left"]), Paragraph("<b>On</b>", st["td"]), Paragraph("<b>On</b>", st["td"]), Paragraph("<b>On</b>", st["td"]), Paragraph("<b>On</b>", st["td"]), Paragraph("T = 0.371535", st["td"])],
        [Paragraph("C4", st["td"]), Paragraph("w/o Evidence Sufficiency", st["td_left"]), Paragraph("Off", st["td"]), Paragraph("On", st["td"]), Paragraph("On", st["td"]), Paragraph("On", st["td"]), Paragraph("T = 0.630957", st["td"])],
        [Paragraph("C5", st["td"]), Paragraph("w/o Claim Verification", st["td_left"]), Paragraph("On", st["td"]), Paragraph("Off", st["td"]), Paragraph("On", st["td"]), Paragraph("Lex/Ex.*", st["td"]), Paragraph("T = 0.630957", st["td"])],
        [Paragraph("C6", st["td"]), Paragraph("w/o Contradiction Detection", st["td_left"]), Paragraph("On", st["td"]), Paragraph("On", st["td"]), Paragraph("Off", st["td"]), Paragraph("On", st["td"]), Paragraph("T = 3.162278", st["td"])],
    ]
    story.append(_styled_table(cfg_rows, [0.42 * inch, 2.02 * inch, 0.72 * inch, 0.72 * inch, 0.84 * inch, 0.72 * inch, 1.70 * inch]))
    story.append(Paragraph("Table 1. Six controlled configurations (*C5 keeps citation existence/lexical checks without NLI entailment). C2–C6 share 200/200 byte-identical raw generations. C1/C2 use constructed baseline scores, not native model probabilities.", st["caption"]))
    story.append(Paragraph(
        "<b>Concise Metric Definitions:</b> <i>Coverage</i> = fraction answered. <i>Refusal F1</i> = harmonic mean of precision/recall "
        "predicting benchmark abstain target. <i>FRR (complete)</i> = fraction of complete scenarios falsely refused. <i>Conflict F1</i> = "
        "F1 detecting contradictory scenarios. <i>Brier</i> = mean squared error of confidence vs. binary proxy (lower better). "
        "<i>ECE</i> = binned confidence-accuracy gap (lower better). <i>AUROC</i> = ranking discrimination (0.5 random, 1.0 perfect). "
        "<i>AURC</i> = area under risk–coverage curve (lower better).",
        st["meta"],
    ))

    story.append(Paragraph("12. Evaluation Protocols &amp; 13. Statistical Methodology", st["h1"]))
    story.append(Paragraph(
        "Phase 7 executed <b>1,200 controlled runs</b> in 6 resumable batches on Colab Tesla T4 (37.3 min; commit "
        "<font name='Courier'>7108cfe</font>, <font name='Courier'>git_dirty=false</font>, <font name='Courier'>resume_idempotent=true</font>, "
        "0.00e+00 offline-to-live policy parity diff across 800 C3–C6 runs). Paired 95% confidence intervals use <b>10,000-resample "
        "cluster bootstrap</b> grouped by <font name='Courier'>base_question_id</font>. Because C1 (constant 1.0, tie group 200) and "
        "C2 (binary 0/1, tie group 190) carry constructed scores with massive ties, <b>Phase 8B</b> computed exact expected risk–coverage "
        "curves under uniform random tie breaking, and <b>Phase 10B</b> (<font name='Courier'>phase10b_tie_aware_bootstrap_addendum.json</font>) "
        "recomputed matching tie-aware paired bootstrap 95% CIs (exact 0.0000 agreement with Phase 8B across all 6 configs). Original "
        "Phase 7 order-dependent artifacts remain unmodified.",
        st["body"],
    ))

    # ---- CONTROLLED RESULTS ----
    story.append(Paragraph("14. Controlled Experimental Results (1,200 Runs)", st["h1"]))
    m = metrics["metrics_by_config"]
    tie = addendum["tie_aware_risk_coverage"]
    ar = p11a["always_refuse_baseline"]
    pm = p11a["metrics_by_config"]
    ut = p11a["c2_vs_c3_absolute_utility_tradeoff"]
    main_rows = [[
        Paragraph("Cfg", st["th"]), Paragraph("Cov.", st["th"]), Paragraph("EvOk/Srv*", st["th"]), Paragraph("SelAcc*", st["th"]),
        Paragraph("Ref. F1", st["th"]), Paragraph("FRR", st["th"]), Paragraph("BalAcc", st["th"]),
        Paragraph("Conf. F1<br/>(C/P)", st["th"]), Paragraph("Brier*", st["th"]), Paragraph("ECE*", st["th"]),
        Paragraph("AUROC*", st["th"]), Paragraph("AURC†", st["th"]), Paragraph("ms", st["th"]),
    ]]
    main_rows.append([
        Paragraph("<i>AlwRef</i>", st["td"]),
        Paragraph("0.000", st["td"]),
        Paragraph("0/0", st["td"]),
        Paragraph("—", st["td"]),
        Paragraph(f"<b>{ar['refusal_f1']:.3f}</b>", st["td"]),
        Paragraph(f"{ar['false_refusal_rate']:.3f}", st["td"]),
        Paragraph(f"{ar['balanced_decision_accuracy']:.3f}", st["td"]),
        Paragraph("—", st["td"]),
        Paragraph("—", st["td"]),
        Paragraph("—", st["td"]),
        Paragraph("—", st["td"]),
        Paragraph("—", st["td"]),
        Paragraph("—", st["td"]),
    ])
    for cid in CFG_ORDER:
        cm = m[cid]
        ps = pm[cid]
        cal = cm["candidate_proxy_calibration"]
        c_case = ps["conflict_f1_case_level"]["f1"]
        c_pair = ps["conflict_f1_pair_level"]["f1"]
        main_rows.append([
            Paragraph(f"<b>{CFG_SHORT[cid]}</b>" if cid == "C3_trustrag_full" else CFG_SHORT[cid], st["td"]),
            Paragraph(f"{cm['coverage']:.3f}", st["td"]),
            Paragraph(f"{ps['served_ev_supported_proxy_count']}/{ps['served_answers_total']}", st["td"]),
            Paragraph(f"{cm['proxy_selective_accuracy']:.3f}", st["td"]),
            Paragraph(f"{cm['refusal_f1']:.3f}", st["td"]),
            Paragraph(f"{cm['false_refusal_rate']:.3f}", st["td"]),
            Paragraph(f"<b>{ps['balanced_decision_accuracy']:.3f}</b>" if cid == "C3_trustrag_full" else f"{ps['balanced_decision_accuracy']:.3f}", st["td"]),
            Paragraph(f"{c_case:.2f}/{c_pair:.2f}", st["td"]),
            Paragraph(f"{cal['brier']:.4f}", st["td"]),
            Paragraph(f"{cal['ece']:.4f}", st["td"]),
            Paragraph(f"{cal['auroc']:.4f}", st["td"]),
            Paragraph(f"{tie[cid]['aurc_tie_aware']:.4f}", st["td"]),
            Paragraph(f"{cm['latency_mean_ms']:.0f}", st["td"]),
        ])
    story.append(_styled_table(main_rows, [0.48 * inch, 0.48 * inch, 0.58 * inch, 0.53 * inch, 0.50 * inch, 0.46 * inch, 0.52 * inch, 0.62 * inch, 0.55 * inch, 0.52 * inch, 0.58 * inch, 0.58 * inch, 0.74 * inch]))
    story.append(Paragraph("Table 2. Main Phase 7 controlled results (n = 200 each) plus analytical Always Refuse baseline. *Automated rubric-alias proxy (not verified accuracy). †Tie-aware expected AURC (Phase 8B / 10B). Conf. F1 shows case-level / passage-pair-level.", st["caption"]))
    story.append(Paragraph(
        f"<b>Post-Hoc Baseline, Utility Trade-Off &amp; Metric Clarifications (Phase 11A):</b> Because 150/200 (75%) scenarios belong "
        f"to the abstain class, analytical <i>Always Refuse</i> achieves Refusal P={ar['refusal_precision']:.2f}, R={ar['refusal_recall']:.2f}, "
        f"<b>F1={ar['refusal_f1']:.6f}</b> (higher than C3!), FRR=100%, and <b>BalAcc={ar['balanced_decision_accuracy']:.2f}</b>. "
        f"Balanced decision accuracy (0.5×[(1−FRR)+Refusal Recall]) corrects for this imbalance: <b>C3 leads at {pm['C3_trustrag_full']['balanced_decision_accuracy']:.3f}</b>. "
        f"Absolute utility trade-off (C3 vs. C2): C3 blocked {abs(ut['delta_C3_minus_C2_unanswerable_answered'])} defective-context answers "
        f"({ut['C2_unanswerable_answered_count']}→{ut['C3_unanswerable_answered_count']}) while serving "
        f"<b>{ut['C3_served_ev_supported_proxy_count']}/{ut['C3_served_total']}</b> vs. <b>{ut['C2_served_ev_supported_proxy_count']}/{ut['C2_served_total']}</b> "
        f"ev-supported proxy-correct answers ({ut['delta_C3_minus_C2_ev_supported_proxy_served']:+d}) and "
        f"{ut['C3_served_factual_proxy_count']} vs. {ut['C2_served_factual_proxy_count']} factual-alias proxy-correct answers "
        f"({ut['delta_C3_minus_C2_factual_proxy_served']:+d}). "
        f"<b>Conflict F1:</b> case-level {pm['C3_trustrag_full']['conflict_f1_case_level']['f1']:.4f} (has_conflict @0.65 OR conflict refusal) vs. "
        f"pair-level {pm['C3_trustrag_full']['conflict_f1_pair_level']['f1']:.4f} (against conflict_pairs_gold). "
        f"<b>Matched coverage:</b> ranks all 200 items — 0 native abstentions enter top-k at 0.250–0.500, while C3/C4/C5 counterfactually include native abstentions at 0.750 (e.g., C5: 6) and all non-C1 configs at 1.000.",
        st["meta"],
    ))
    story.append(_fig_block("fig03_config_comparison.png", "Figure 3. Headline configuration comparison (C1–C6, n = 200 scenarios each).", st, width_in=6.15))
    story.append(_fig_block("fig04_condition_abstention.png", "Figure 4. Abstention rate by evidence condition across all six configurations C1–C6 (n = 50 per bar).", st, width_in=6.15))

    mc = metrics["matched_coverage_tie_aware"]
    mc_rows = [[Paragraph("Target Cov.", st["th"])] + [Paragraph(CFG_SHORT[c], st["th"]) for c in CFG_ORDER]]
    for cov_key in ["0.250", "0.350", "0.425", "0.500", "0.750"]:
        mc_rows.append([Paragraph(cov_key, st["td"])] + [Paragraph(f"{mc[cid][cov_key]['selective_accuracy_tie_aware']:.3f}", st["td"]) for cid in CFG_ORDER])
    story.append(_styled_table(mc_rows, [1.02 * inch] + [1.02 * inch] * 6))
    story.append(Paragraph("Table 3. Tie-aware matched-coverage selective accuracy (proxy). C3 beats C2 by +21.7 to +37.7 pp across 0.250–0.500.", st["caption"]))

    # ---- CALIBRATION & RISK-COVERAGE ----
    story.append(Paragraph("15. Calibration and Risk–Coverage Analysis", st["h1"]))
    story.append(_fig_block("fig05_risk_coverage.png", "Figure 5. Tie-aware expected risk–coverage curves (C1 constant and C2 binary constructed scores remain flat across tied groups).", st, width_in=5.95))
    story.append(_fig_block("fig06_calibration_reliability.png", "Figure 6. Held-out reliability diagrams and pre- vs. post-calibration Brier shift (C3 worsened 0.2102 → 0.2406 under T = 0.3715).", st, width_in=6.25))
    story.append(Paragraph(
        "<b>Key Negative Finding (H5 Not Supported on Brier / Mixed on ECE):</b> Temperature scaling preserved ranking (AUROC 0.8945, AURC 0.4775), "
        "yet C3's dev-fitted temperature (T = 0.3715, n = 50 AI-reviewed dev targets) <b>worsened held-out Brier from 0.2102 "
        "(raw) to 0.2406 (+0.0304)</b> while ECE improved marginally (0.2949 → 0.2857). Inside C3's 0.90–1.00 bin (n = 64, mean "
        "confidence 0.987), the automated support proxy agreed on only <b>35 of 64 (54.7%)</b> scenarios.",
        st["body"],
    ))
    dvt = metrics["dev_vs_heldout_test"]
    dvt_rows = [[
        Paragraph("Cfg (T)", st["th"]), Paragraph("Dev AI → Test* Brier", st["th"]), Paragraph("Dev AI → Test* ECE", st["th"]),
        Paragraph("Dev AI → Test* AUROC", st["th"]), Paragraph("Dev → Test FRR", st["th"]), Paragraph("Dev → Test Ref. F1", st["th"]),
    ]]
    for cid in ["C3_trustrag_full", "C4_no_evidence_sufficiency", "C5_no_claim_verification", "C6_no_contradiction_detection"]:
        v = dvt[cid]
        dvt_rows.append([
            Paragraph(f"{CFG_SHORT[cid]} ({v['fitted_temperature']:.2f})", st["td"]),
            Paragraph(f"{v['dev_oof_brier']:.4f} → {v['test_brier']:.4f}", st["td"]),
            Paragraph(f"{v['dev_oof_ece']:.4f} → {v['test_ece']:.4f}", st["td"]),
            Paragraph(f"{v['dev_oof_auroc']:.4f} → {v['test_auroc']:.4f}", st["td"]),
            Paragraph(f"{v['dev_full_frr']:.3f} → {v['test_frr']:.3f}", st["td"]),
            Paragraph(f"{v['dev_oof_refusal_f1']:.3f} → {v['test_refusal_f1']:.3f}", st["td"]),
        ])
    story.append(_styled_table(dvt_rows, [1.02 * inch, 1.32 * inch, 1.25 * inch, 1.25 * inch, 1.15 * inch, 1.15 * inch]))
    story.append(Paragraph("Table 4. Development OOF (AI-reviewed targets) vs. held-out test (automated proxy*) shift across C3–C6.", st["caption"]))

    # ---- ABLATIONS & CORRECTED TIE-AWARE CIS ----
    story.append(Paragraph("16. Ablation Studies &amp; Reconciled Tie-Aware Bootstrap CIs", st["h1"]))
    story.append(_fig_block("fig07_ablation_comparison.png", "Figure 7. Controlled ablation comparison (C3–C6, shared raw generations, independently fitted temperatures).", st, width_in=6.1))
    story.append(_fig_block("fig08_bootstrap_forest.png", "Figure 8. Paired question-group bootstrap 95% CIs (10,000 draws; right panel uses corrected Phase 10B tie-aware AURC).", st, width_in=6.3))

    pdiffs = boot["paired_diff_95_cis"]
    ta_cis = p10b["paired_diff_tie_aware_aurc_95_cis"]
    b_rows = [[
        Paragraph("Pair", st["th"]), Paragraph("Δ Refusal F1", st["th"]), Paragraph("Δ FRR (comp)", st["th"]),
        Paragraph("Δ Brier*", st["th"]), Paragraph("Δ Tie-Aware AURC† (P10B)", st["th"]), Paragraph("Historical P7 Δ AURC*", st["th"]),
    ]]
    for pair_key, vals in pdiffs.items():
        def _fmt(k: str) -> str:
            d = vals[k]
            return f"{d['point_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
        ta = ta_cis[pair_key]
        b_rows.append([
            Paragraph(pair_key, st["td"]),
            Paragraph(_fmt("refusal_f1"), st["td"]),
            Paragraph(_fmt("false_refusal_rate"), st["td"]),
            Paragraph(_fmt("candidate_brier"), st["td"]),
            Paragraph(f"<b>{ta['tie_aware_point_diff']:+.4f} [{ta['tie_aware_ci_low']:+.4f}, {ta['tie_aware_ci_high']:+.4f}]</b>", st["td"]),
            Paragraph(f"{ta['historical_phase7_point_diff']:+.4f} [{ta['historical_phase7_ci_low']:+.4f}, {ta['historical_phase7_ci_high']:+.4f}]", st["td"]),
        ])
    story.append(_styled_table(b_rows, [0.76 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.50 * inch, 1.43 * inch]))
    story.append(Paragraph("Table 5. Reconciled Phase 10B tie-aware paired bootstrap 95% CIs alongside historical Phase 7 order-dependent estimates.", st["caption"]))
    story.append(Paragraph(
        "<b>Confounding Note:</b> Independently fitted temperatures (C3=0.3715, C4=0.6310, C5=0.6310, C6=3.1623) <b>confound "
        "causal interpretation of threshold-dependent ablation differences</b> (especially FRR and Refusal F1 at the shared 0.30 cutoff "
        "— e.g., C6's flattening T = 3.1623 amplified complete FRR to 48%). Threshold-free AUROC and tie-aware AURC provide cleaner component comparisons: C3 vs. C4 "
        "is null (+0.0046 [−0.0050, +0.0165]), while C3 materially beats C5 (−0.0813) and C6 (−0.1390).",
        st["body"],
    ))

    # ---- FULL UNTRUNCATED 30-CASE FAILURE TABLE ----
    story.append(Paragraph("17. Failure Analysis (Complete 30 Stratified Cases)", st["h1"]))
    story.append(_fig_block("fig09_failure_taxonomy.png", "Figure 9. Stratified failure-analysis sample taxonomy (seed = 42; AI-assisted diagnostics pending human review).", st, width_in=5.95))
    story.append(Paragraph(
        "Table 6 presents <b>complete, untruncated</b> AI-assisted diagnostic notes for all 30 reproducibly sampled cases "
        "using human-readable decision labels (see Appendix A for raw status mappings). Five of six C3 complete false refusals "
        "(F02–F06) stemmed from meta-clause/citation-wrapper phrasing; F01 was an NLI false-positive conflict; F13 revealed the "
        "bracketed [Insufficient Evidence] regex gap; F07 was C3's sole missed contradiction (min = 0.3879).",
        st["body"],
    ))
    f_rows = [[
        Paragraph("ID", st["th"]), Paragraph("Example", st["th"]), Paragraph("Cfg", st["th"]),
        Paragraph("Category", st["th"]), Paragraph("Decision", st["th"]), Paragraph("Complete AI-Assisted Diagnostic Note (not human-verified)", st["th"]),
    ]]
    for row in failures:
        note_clean = _esc(row["ai_diagnostic_note"]).replace("-&gt;", "→").replace("  ", " ")
        f_rows.append([
            Paragraph(_esc(row["failure_id"]), st["td"]),
            Paragraph(_esc(row["example_id"]), st["td_left"]),
            Paragraph(_esc(CFG_SHORT.get(row["config_id"], row["config_id"])), st["td"]),
            Paragraph(_esc(row["sampling_category"].replace("_", " ")), st["td_left"]),
            Paragraph(_esc(READABLE_STATUS.get(row["predicted_status"], row["predicted_status"])), st["td"]),
            Paragraph(note_clean, st["td_left"]),
        ])
    story.append(_styled_table(f_rows, [0.36 * inch, 0.90 * inch, 0.33 * inch, 1.24 * inch, 0.95 * inch, 3.36 * inch], pad_v=1.9))
    story.append(Paragraph("Table 6. Complete untruncated 30-case stratified failure sample (repeats header cleanly across pages).", st["caption"]))

    # ---- END-TO-END DEMO & SOLAR INVERTER ----
    story.append(KeepTogether([
        Paragraph("18. Independent End-to-End Demonstrations (Phase 9A / 9C, n = 16)", st["h1"]),
        _fig_block("fig10_end_to_end_results.png", "Figure 10. Genuine end-to-end Northport demo results (n = 16, Hybrid RRF, Tesla T4): 6.25% coverage, 75% supported FRR, and corrected 10/16 native generator abstention count.", st, width_in=6.35),
    ]))
    story.append(Paragraph(
        "Executed on Colab Tesla T4 (<font name='Courier'>a5cc2a1</font>, 25.686 s total, mean 1,604.8 ms, retrieval 17.48 ms) "
        "over an independent 18-document, 16-question synthetic corpus (<i>Northport</i>; zero detected overlap with frozen test_v1.2). "
        "All 12/12 expected relevant docs were retrieved inside top-4, yet overall coverage was <b>6.25% (1/16)</b> and supported FRR "
        "was <b>75.0% (3/4)</b>. <b>Native generator abstention accounted for 10 of 16 runs</b>: 9 challenging cases (DEMO05–DEMO12, "
        "DEMO16) plus 1 supported false abstention (DEMO04). Verification actively blocked one-sided conflicting drafts on DEMO13, "
        "DEMO14, and DEMO15.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Distinct Causes of the 3/4 (75%) Supported False Refusals:</b> Only <b>two</b> supported cases (<b>DEMO01</b>, 48 V rover; "
        "<b>DEMO03</b>, 68% humidity) were refused due to <b>off-topic conflicting pairs pulled into top-4 context</b> "
        "(ferry speed, min=0.9966; seed-vault temp, min=0.9990). Across all non-contradictory queries, <b>7 of 12</b> "
        "(DEMO01, DEMO03, DEMO06, DEMO09–DEMO12) <i>retrieved</i> an unrelated conflict pair — distinct from the 2 supported cases "
        "<i>actually refused</i> by it. <b>DEMO04</b> (water tower, 0 conflicts, sufficiency 0.950) was a <b>separate generator false "
        "native abstention</b>.",
        st["body"],
    ))
    p9_rows = [[Paragraph("Demo", st["th"]), Paragraph("Scenario", st["th"]), Paragraph("Rank-1 Doc", st["th"]), Paragraph("Decision", st["th"]), Paragraph("Conflict", st["th"]), Paragraph("Conf.", st["th"]), Paragraph("ms", st["th"])]]
    for pc in p9c["per_case_summary"]:
        p9_rows.append([
            Paragraph(pc["demo_id"], st["td"]),
            Paragraph(pc["scenario"], st["td"]),
            Paragraph(str(pc["top1_doc_id"] or "—"), st["td_left"]),
            Paragraph(READABLE_STATUS.get(pc["status"], pc["status"]), st["td"]),
            Paragraph(f"{pc['max_conflict_score']:.3f}" if pc["max_conflict_score"] is not None else "—", st["td"]),
            Paragraph(f"{pc['calibrated_confidence']:.3f}" if pc["calibrated_confidence"] is not None else "—", st["td"]),
            Paragraph(f"{pc['end_to_end_ms']:.0f}", st["td"]),
        ])
    story.append(_styled_table(p9_rows, [0.62 * inch, 0.92 * inch, 1.50 * inch, 1.72 * inch, 0.80 * inch, 0.78 * inch, 0.80 * inch], pad_v=2.6))
    story.append(Paragraph("Table 7. Complete 16-case independent Northport end-to-end demonstration log (human-readable labels).", st["caption"]))

    story.append(Paragraph("19. Custom Solar Inverter Case Study", st["h1"]))
    story.append(Paragraph(
        f"Query: <i>\"{_esc(custom['question'])}\"</i> (Manual A: 5-year vs. Bulletin B: 10-year). Hybrid RRF retrieved both in "
        "<b>12.04 ms</b>. The generator drafted a hedged synthesis: <i>\""
        + _esc(custom["generated_candidate_text"])
        + "\"</i> Verification blocked it via bidirectional NLI (<b>min=0.9927</b>; A→B=0.9985, B→A=0.9927; "
        "<font name='Courier'>r_raw = 0.85 × 0.9927 = 0.843795</font>; cal. conf.=0.0106), claim check (CONTRADICTED, 0.9814), "
        "and citations (0/2 single-passage entailment). Served <b>Refuse: Conflict</b> in <b>1,712.152 ms</b>.",
        st["body"],
    ))

    # ---- PERFORMANCE, DASHBOARD, LIMITATIONS, FUTURE, CONCLUSION ----
    story.append(Paragraph("20. Computational Performance &amp; Resource Footprint", st["h1"]))
    lat_rows = [
        [Paragraph("Track / Config", st["th"]), Paragraph("Mean ms", st["th"]), Paragraph("Median ms", st["th"]), Paragraph("p95 ms", st["th"]), Paragraph("Memory / Notes (Tesla T4)", st["th"])],
        [Paragraph("Phase 7 C1", st["td_left"]), Paragraph("1,209.6", st["td"]), Paragraph("1,014.8", st["td"]), Paragraph("2,741.9", st["td"]), Paragraph("No prompt checks or verification", st["td_left"])],
        [Paragraph("Phase 7 C2", st["td_left"]), Paragraph("1,800.5", st["td"]), Paragraph("1,707.0", st["td"]), Paragraph("3,783.5", st["td"]), Paragraph("AI with prompt-only checks", st["td_left"])],
        [Paragraph("<b>Phase 7 C3</b>", st["td_left"]), Paragraph("<b>2,093.0</b>", st["td"]), Paragraph("1,957.3", st["td"]), Paragraph("4,287.9", st["td"]), Paragraph("+292.5 ms (+16.2%) vs C2 · 3,783.2 MB steady VRAM (+0.0 drift)", st["td_left"])],
        [Paragraph("Phase 9A Demo (n=16)", st["td_left"]), Paragraph("1,604.8", st["td"]), Paragraph("1,564.9", st["td"]), Paragraph("—", st["td"]), Paragraph("Total 25.686 s · Retrieval mean 17.48 ms", st["td_left"])],
        [Paragraph("Phase 9A Custom Query", st["td_left"]), Paragraph("1,712.2", st["td"]), Paragraph("—", st["td"]), Paragraph("—", st["td"]), Paragraph("Chunk 0.12 · Index 14.67 · Ret. 12.04 ms", st["td_left"])],
    ]
    story.append(_styled_table(lat_rows, [1.55 * inch, 0.78 * inch, 0.78 * inch, 0.72 * inch, 3.31 * inch]))
    story.append(Paragraph("Table 8. Execution latency across genuine Tesla T4 controlled and end-to-end runs.", st["caption"]))

    story.append(Paragraph("21. Dual-Audience Interactive Research Dashboard", st["h1"]))
    story.append(Paragraph(
        "The offline-first Streamlit + Plotly dashboard (<font name='Courier'>ui/app.py</font>) provides <b>18 verified pages</b> "
        "across <b>Simple Mode (default)</b> and <b>Research Mode</b>. Simple Mode presents plain-English summaries, expandable "
        "technical details, and transparent end-to-end metrics (6.25% coverage, 75% supported FRR, 10/16 native abstentions). "
        "Research Mode exposes grouped NLI charts, tie-aware risk–coverage curves, bootstrap forest plots, ablations, the 30-case "
        "failure explorer, SHA-256 verification, and a 16-term glossary. Page <b>9 · Ask Your Own Question</b> strictly separates "
        "controlled results, the 17 saved T4 runs, a keyword-only BM25 preview, and backend-gated live mode.",
        st["body"],
    ))

    story.append(Paragraph("22. Limitations and Threats to Validity", st["h1"]))
    for lim in [
        "<b>AI-Assisted Labels (human_verified=false):</b> Benchmark reviews, automated rubric-alias proxies, and 30 failure diagnostics require independent human annotation before confirmatory claims.",
        "<b>Small Synthetic Samples &amp; Target Shift:</b> 50 controlled base questions and 16 Northport queries cannot generalize broadly; dev calibration used AI-reviewed targets while held-out test used automated rubric proxies.",
        "<b>Calibration &amp; Threshold Confounding:</b> T = 0.3715 worsened held-out C3 Brier (0.2102 → 0.2406), and independently fitted temperatures (C3–C6) confound threshold-dependent ablation metrics.",
        "<b>Unconditional Conflict Pollution &amp; Generator Abstention:</b> 7/12 non-contradictory end-to-end queries retrieved unrelated conflicts (2/4 supported FRRs: DEMO01, DEMO03); DEMO04 was a separate generator abstention.",
        "<b>Single Model Pair &amp; Unpinned Cloud Revisions:</b> Results reflect Qwen2.5-1.5B + DeBERTa-v3-large; HF model-commit SHAs and Colab wheel pins were not stored in run metadata.",
        "<b>Known Unpatched Software Gaps:</b> Bracketed [Insufficient Evidence] regex miss (T033_partial) and meta-clause phrasing sensitivity (F02–F06) remain unpatched for audit fidelity.",
    ]:
        story.append(Paragraph(f"• {lim}", st["bullet"]))

    story.append(Paragraph("23. Future Research Directions", st["h1"]))
    story.append(Paragraph(
        "All proposals are reserved for fresh independent held-out evaluation (never tuned on frozen test_v1.2): "
        "(1) <b>question-scoped contradiction detection</b> restricted to relevant/cited passages; "
        "(2) <b>relevance-aware evidence filtering</b> and controlled reranking ablations; "
        "(3) <b>improved answerability assessment</b> using learned/small-LLM judges; "
        "(4) <b>robust claim and citation parsing</b> stripping meta-clauses and handling bracketed abstention headers; "
        "(5) <b>bounded/regularized calibration</b> on larger dev sets; and "
        "(6) <b>multi-model, independently human-annotated benchmarks</b> (Cohen's κ) across 3B–14B+ generators and alternative verifiers.",
        st["body"],
    ))

    story.append(Paragraph("24. Conclusion", st["h1"]))
    story.append(Paragraph(
        "Under controlled fixed-context testing (1,200 genuine T4 runs), modular evidence verification outperformed prompt-only checks "
        "on refusal F1 (0.823 vs. 0.125), conflict withholding (49/50 vs. 0/50), and tie-aware AURC (0.4775 vs. 0.7372; "
        "Δ = −0.2597 [−0.2879, −0.2261]) for +16.2% mean latency. Equally essential are the negative and mixed findings: lexical "
        "evidence sufficiency yielded null ranking gain (C3 vs. C4), aggressive dev temperature sharpening worsened held-out C3 Brier "
        "(0.2102 → 0.2406), and unconditional pairwise conflict checks over noisy retrieval produced severe over-refusal. "
        "<b>The independent 16-query demo had a 75% supported false refusal rate (3/4): two cases from off-topic conflicts "
        "and one from native generator abstention</b> (10/16 native abstentions overall). TrustRAG "
        "does not eliminate hallucinations, guarantee truth, outperform all systems, or claim production readiness.",
        st["body"],
    ))

    # ---- SECTION 25: VERIFIED REFERENCES + MODEL CARDS ----
    story.append(Paragraph("25. References", st["h1"]))
    refs = [
        "Asai, A., Wu, Z., Wang, Y., Sil, A., &amp; Hajishirzi, H. (2023). <i>Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.</i> arXiv:2310.11511. <a href='https://arxiv.org/abs/2310.11511' color='#0F766E'>https://arxiv.org/abs/2310.11511</a>",
        "BAAI. <i>BAAI/bge-small-en-v1.5 (Model Card).</i> Hugging Face Hub. <a href='https://huggingface.co/BAAI/bge-small-en-v1.5' color='#0F766E'>https://huggingface.co/BAAI/bge-small-en-v1.5</a>",
        "Chen, S., Hua, P., &amp; Xiao, Y. (2026). <i>Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.</i> arXiv:2609.37469. <a href='https://arxiv.org/abs/2609.37469' color='#0F766E'>https://arxiv.org/abs/2609.37469</a>",
        "Cormack, G. V., Clarke, C. L. A., &amp; Büttcher, S. (2009). <i>Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.</i> Proc. 32nd ACM SIGIR. <a href='https://doi.org/10.1145/1571941.1572114' color='#0F766E'>https://doi.org/10.1145/1571941.1572114</a>",
        "Geifman, Y., &amp; El-Yaniv, R. (2017). <i>Selective Classification for Deep Neural Networks.</i> arXiv:1705.08500. <a href='https://arxiv.org/abs/1705.08500' color='#0F766E'>https://arxiv.org/abs/1705.08500</a>",
        "Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). <i>On Calibration of Modern Neural Networks.</i> Proc. ICML (PMLR 70). <a href='https://proceedings.mlr.press/v70/guo17a.html' color='#0F766E'>https://proceedings.mlr.press/v70/guo17a.html</a>",
        "He, P., Gao, J., &amp; Chen, W. (2021). <i>DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.</i> arXiv:2111.09543. <a href='https://arxiv.org/abs/2111.09543' color='#0F766E'>https://arxiv.org/abs/2111.09543</a>",
        "Laurer, M. <i>MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (Model Card).</i> Hugging Face Hub. <a href='https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli' color='#0F766E'>https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli</a>",
        "Laurer, M., van Atteveldt, W., Casas, A., &amp; Welbers, K. (2023). <i>Building Efficient Universal Classifiers with Natural Language Inference.</i> arXiv:2312.17543. <a href='https://arxiv.org/abs/2312.17543' color='#0F766E'>https://arxiv.org/abs/2312.17543</a>",
        "Lewis, P., Perez, E., Piktus, A., et al. (2020). <i>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.</i> NeurIPS 2020. arXiv:2005.11401. <a href='https://arxiv.org/abs/2005.11401' color='#0F766E'>https://arxiv.org/abs/2005.11401</a>",
        "Min, S., Krishna, K., Lyu, X., et al. (2023). <i>FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.</i> arXiv:2305.14251. <a href='https://arxiv.org/abs/2305.14251' color='#0F766E'>https://arxiv.org/abs/2305.14251</a>",
        "Qwen Team. (2024). <i>Qwen2.5 Technical Report.</i> arXiv:2412.15115. <a href='https://arxiv.org/abs/2412.15115' color='#0F766E'>https://arxiv.org/abs/2412.15115</a>",
        "Qwen Team. <i>Qwen/Qwen2.5-1.5B-Instruct (Model Card).</i> Hugging Face Hub. <a href='https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct' color='#0F766E'>https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct</a>",
        "Robertson, S. E., &amp; Zaragoza, H. (2009). <i>The Probabilistic Relevance Framework: BM25 and Beyond.</i> Foundations and Trends in Information Retrieval, 3(4):333–389. <a href='https://doi.org/10.1561/1500000019' color='#0F766E'>https://doi.org/10.1561/1500000019</a>",
        "Setiawan, Y. A. (2026). <i>Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.</i> arXiv:2608.22228. <a href='https://arxiv.org/abs/2608.22228' color='#0F766E'>https://arxiv.org/abs/2608.22228</a>",
        "Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., &amp; Nie, J.-Y. (2024). <i>C-Pack: Packed Resources For General Chinese Embeddings.</i> Proc. 47th ACM SIGIR (SIGIR '24). <a href='https://doi.org/10.1145/3626772.3657878' color='#0F766E'>https://doi.org/10.1145/3626772.3657878</a>",
    ]
    for r in refs:
        story.append(Paragraph(r, st["ref"]))

    # ---- APPENDIX A: REPRODUCIBILITY, STATUS MAPPING & VERSIONS ----
    story.append(Paragraph("Appendix A. Reproducibility, Status Mapping &amp; Versions", st["h1"]))
    story.append(Paragraph(
        "<b>Cross-Platform Reproduction Commands (repo-relative paths):</b>", st["h2"]
    ))
    story.append(Paragraph(
        "# Linux / macOS (from repository root):<br/>"
        "ruff check src tests scripts ui &amp;&amp; pytest -v<br/>"
        "python scripts/analyze_phase11a_release.py &amp;&amp; python scripts/generate_phase10_figures.py<br/>"
        "python scripts/build_phase10_pdf.py &amp;&amp; streamlit run ui/app.py<br/>"
        "# Windows PowerShell (from repository root, separate commands):<br/>"
        ".\\venv\\Scripts\\python.exe -m pytest -v<br/>"
        ".\\venv\\Scripts\\streamlit.exe run ui\\app.py",
        st["code"],
    ))
    story.append(Paragraph(
        "<b>Versions &amp; Pin Disclosures:</b> Colab T4 metadata recorded <font name='Courier'>Python 3.13.18</font>, "
        "<font name='Courier'>PyTorch 2.14.1+cu130</font>, Tesla T4 (14.56 GB VRAM). Cloud wheel versions for "
        "<font name='Courier'>transformers</font>, <font name='Courier'>sentence-transformers</font>, and Hugging Face "
        "model-commit SHA revisions were <b>not pinned</b> in run metadata (explicitly disclosed). Local Windows venv "
        "(Python 3.12.6, CPU-only): <font name='Courier'>torch==2.16.0+cpu, faiss-cpu==1.16.1, rank-bm25==0.2.2, "
        "sentence-transformers==6.3.0, transformers==5.27.1, pydantic==2.14.4, pyyaml==6.0.5, numpy==2.5.5, pandas==3.1.2, "
        "streamlit==1.69.0, plotly==6.9.0, matplotlib==3.11.2, reportlab==5.2.0, pypdf==7.4.2, pypdfium2==5.16.0, "
        "pytest==9.2.0, ruff==0.17.8</font>.",
        st["meta"],
    ))
    map_rows = [
        [Paragraph("Readable Report Label", st["th"]), Paragraph("Simple Mode Label", st["th"]), Paragraph("Raw Internal Status Code", st["th"])],
        [Paragraph("Answer", st["td"]), Paragraph("Answer available", st["td"]), Paragraph("ANSWER", st["mono"])],
        [Paragraph("Answer (Caution)", st["td"]), Paragraph("Answer with caution", st["td"]), Paragraph("ANSWER_WITH_CAUTION", st["mono"])],
        [Paragraph("Refuse: Insufficient", st["td"]), Paragraph("Not enough information", st["td"]), Paragraph("REFUSE_INSUFFICIENT_EVIDENCE", st["mono"])],
        [Paragraph("Refuse: Conflict", st["td"]), Paragraph("Conflicting information detected", st["td"]), Paragraph("REFUSE_CONFLICTING_SOURCES", st["mono"])],
    ]
    story.append(_styled_table(map_rows, [1.85 * inch, 2.35 * inch, 2.94 * inch], pad_v=1.3))
    story.append(Paragraph("Table A1. Mapping between human-readable labels and raw pipeline status codes.", st["caption"]))

    chk_rows = [
        [Paragraph("Repository-Relative Artifact Path", st["th"]), Paragraph("SHA-256 Digest (44 total enforced in pytest)", st["th"])],
        [Paragraph("experiments/artifacts/phase7_controlled_1200.jsonl", st["td_left"]), Paragraph("c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499", st["mono"])],
        [Paragraph("experiments/artifacts/phase7_controlled_1200.jsonl.meta.json", st["td_left"]), Paragraph("5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60", st["mono"])],
        [Paragraph("experiments/artifacts/phase7_controlled_1200_resume_check.json", st["td_left"]), Paragraph("18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f", st["mono"])],
        [Paragraph("experiments/configs/phase5e_frozen_exploratory_policy.json", st["td_left"]), Paragraph("a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0", st["mono"])],
        [Paragraph("data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl", st["td_left"]), Paragraph("c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47", st["mono"])],
        [Paragraph("experiments/artifacts/phase9a_end_to_end_demo_16.jsonl", st["td_left"]), Paragraph("e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020", st["mono"])],
        [Paragraph("experiments/artifacts/phase9a_end_to_end_demo_16_summary.json", st["td_left"]), Paragraph("856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d", st["mono"])],
        [Paragraph("experiments/artifacts/phase9a_custom_query_result.json", st["td_left"]), Paragraph("43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84", st["mono"])],
    ]
    story.append(_styled_table(chk_rows, [3.05 * inch, 4.09 * inch], pad_v=1.3))
    story.append(Paragraph("Table A2. Key repository artifact SHA-256 digests. Full test suite verifies 44 protected hashes (121 passing tests).", st["caption"]))

    doc.multiBuild(story, canvasmaker=NumberedCanvas)
    from pypdf import PdfReader
    return len(PdfReader(str(OUT_PDF)).pages)


if __name__ == "__main__":
    pages = build_pdf()
    print(f"Built {OUT_PDF} ({pages} pages, {OUT_PDF.stat().st_size / 1024:.1f} KB)")
