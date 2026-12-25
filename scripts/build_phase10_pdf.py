"""Build publication-quality 15-25 page academic PDF for TrustRAG (Phase 10).

Reads genuine project JSON/CSV artifacts + the 10 generated figures in
``docs/research/figures/`` and produces ``docs/research/TrustRAG_Research_Report.pdf``.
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
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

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


class NumberedCanvas(canvas.Canvas):
    """Adds clean running headers and 'Page X of Y' footers (skipping title page)."""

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
                self.line(0.75 * inch, h - 0.56 * inch, w - 0.75 * inch, h - 0.56 * inch)
                self.setFont("Helvetica", 7.8)
                self.setFillColor(MUTED)
                self.drawString(0.75 * inch, h - 0.48 * inch, "TrustRAG Research Report  ·  Hameed Ashfaq")
                self.drawRightString(w - 0.75 * inch, h - 0.48 * inch, "Independent Exploratory Technical Report")
                self.line(0.75 * inch, 0.56 * inch, w - 0.75 * inch, 0.56 * inch)
                self.drawString(0.75 * inch, 0.42 * inch, "human_verified=false · confirmatory=false · automated rubric proxies")
                self.drawRightString(w - 0.75 * inch, 0.42 * inch, f"Page {pnum} of {total}")
                self.restoreState()
            super().showPage()
        super().save()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TitleCustom", parent=base["Title"], fontName="Helvetica-Bold", fontSize=18.5, leading=23.5, textColor=SLATE, alignment=TA_LEFT, spaceAfter=10),
        "subtitle": ParagraphStyle("SubtitleCustom", parent=base["Normal"], fontName="Helvetica", fontSize=10.5, leading=15, textColor=TEAL, spaceAfter=12),
        "meta": ParagraphStyle("Meta", parent=base["Normal"], fontName="Helvetica", fontSize=9.0, leading=13.5, textColor=MUTED, spaceAfter=6),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=12.8, leading=16.5, textColor=SLATE, spaceBefore=13, spaceAfter=5, keepWithNext=True),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=TEAL, spaceBefore=9, spaceAfter=3, keepWithNext=True),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontName="Times-Roman", fontSize=10.0, leading=14.0, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=6.5),
        "bullet": ParagraphStyle("Bullet", parent=base["Normal"], fontName="Times-Roman", fontSize=9.6, leading=13.4, textColor=SLATE, leftIndent=14, firstLineIndent=-8, spaceAfter=3.8),
        "caption": ParagraphStyle("Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.0, leading=10.8, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8),
        "callout": ParagraphStyle("Callout", parent=base["Normal"], fontName="Helvetica", fontSize=8.6, leading=12.2, textColor=SLATE),
        "th": ParagraphStyle("TH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.4, leading=9.2, textColor=colors.white, alignment=TA_CENTER),
        "td": ParagraphStyle("TD", parent=base["Normal"], fontName="Helvetica", fontSize=7.3, leading=9.2, textColor=SLATE, alignment=TA_CENTER),
        "td_left": ParagraphStyle("TDL", parent=base["Normal"], fontName="Helvetica", fontSize=7.3, leading=9.2, textColor=SLATE, alignment=TA_LEFT),
        "ref": ParagraphStyle("Ref", parent=base["Normal"], fontName="Times-Roman", fontSize=8.9, leading=12.4, textColor=SLATE, leftIndent=16, firstLineIndent=-16, spaceAfter=4.5),
        "mono": ParagraphStyle("Mono", parent=base["Normal"], fontName="Courier", fontSize=6.7, leading=8.8, textColor=SLATE),
    }


def _callout(text: str, st: dict[str, ParagraphStyle], *, warn: bool = False) -> Table:
    bg = WARN_BG if warn else TEAL_BG
    bd = WARN_BORDER if warn else TEAL
    tbl = Table([[Paragraph(text, st["callout"])]], colWidths=[6.9 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, bd),
                ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return tbl


def _styled_table(rows: list[list[Any]], col_widths: list[float]) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SLATE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, RULE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return t


def _fig_block(filename: str, caption: str, st: dict[str, ParagraphStyle], width_in: float = 6.7) -> KeepTogether:
    img_path = FIG / filename
    img = Image(str(img_path))
    ratio = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width_in * inch
    img.drawHeight = width_in * ratio * inch
    return KeepTogether([Spacer(1, 5), img, Paragraph(caption, st["caption"])])


def build_pdf() -> int:
    metrics = json.loads((ART / "phase7_metrics_summary.json").read_text(encoding="utf-8"))
    boot = json.loads((ART / "phase7_bootstrap_cis.json").read_text(encoding="utf-8"))
    addendum = json.loads((ART / "phase8b_statistical_addendum.json").read_text(encoding="utf-8"))
    p9c = json.loads((ART / "phase9c_metrics_summary.json").read_text(encoding="utf-8"))
    custom = json.loads((ART / "phase9a_custom_query_result.json").read_text(encoding="utf-8"))
    with (ART / "phase7_failure_analysis_30.csv").open(encoding="utf-8") as fh:
        failures = list(csv.DictReader(fh))

    st = _styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.72 * inch,
        title="TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation",
        author="Hameed Ashfaq",
    )

    story: list[Any] = []

    # ---- PAGE 1: TITLE PAGE & ABSTRACT ----
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph("INDEPENDENT EXPLORATORY TECHNICAL REPORT  ·  DECEMBER 2026", ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=8.0, textColor=TEAL, spaceAfter=10)))
    story.append(Paragraph(
        "TrustRAG: A Controlled Evaluation of Evidence Verification and Uncertainty-Aware Abstention in Retrieval-Augmented Generation",
        st["title"],
    ))
    story.append(Paragraph("Empirical Ablations, Calibration Shift, Failure Taxonomy &amp; End-to-End Transfer Audit", st["subtitle"]))
    story.append(Table([[""]], colWidths=[6.9 * inch], style=[("LINEABOVE", (0, 0), (-1, 0), 2.0, TEAL)]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<b>Author:</b> Hameed Ashfaq &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>Status:</b> Exploratory, Not Peer-Reviewed &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>Baseline Commit:</b> <font name='Courier'>07b690a</font><br/>"
        "<b>Controlled Run:</b> 1,200 Tesla T4 evals (<font name='Courier'>7108cfe</font>) &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>End-to-End Demo:</b> 17 Tesla T4 runs (<font name='Courier'>a5cc2a1</font>) &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>Integrity:</b> 44 SHA-256 hashes, 121 passing tests",
        st["meta"],
    ))
    story.append(Spacer(1, 10))
    story.append(_callout(
        "<b>AI-Assistance &amp; Research Integrity Disclosure:</b> This is an independent, exploratory, "
        "AI-assisted research project — not a peer-reviewed publication, with no institutional affiliation, "
        "supervisor, or university endorsement claimed. AI coding and analysis assistants contributed to "
        "implementation, benchmark drafting and reconciliation, automated rubric-proxy scoring, failure triage "
        "notes, figure generation, and manuscript editing under the author's direction. All reported metrics "
        "come directly from genuine non-mock Google Colab Tesla T4 artifacts. Raw Phase 7 records retain "
        "<font name='Courier'>factual_correct=null</font> and <font name='Courier'>evidence_supported_correct=null</font>; "
        "QA correctness and calibration figures use automated rubric-alias proxies "
        "(<font name='Courier'>human_verified=false</font>, <font name='Courier'>confirmatory=false</font>).",
        st,
        warn=True,
    ))
    story.append(Spacer(1, 14))
    story.append(Paragraph("Abstract", st["h1"]))
    story.append(Paragraph(
        "Retrieval-Augmented Generation (RAG) reduces reliance on parametric memory, yet compact frozen language "
        "models often produce confident, unsupported answers when retrieved context is incomplete, missing decisive "
        "facts, or internally contradictory. This report presents <b>TrustRAG</b>, a controlled, reproducible "
        "empirical evaluation of modular evidence verification and uncertainty-aware abstention mechanisms. "
        "Existing techniques — hybrid retrieval, Reciprocal Rank Fusion, Natural Language Inference (NLI) "
        "verification, contradiction detection, and temperature scaling — are evaluated rather than claimed as novel inventions.",
        st["body"],
    ))
    story.append(Paragraph(
        "We evaluate <b>six configurations (C1–C6)</b> on a frozen paired benchmark of <b>50 unique questions across "
        "200 evidence scenarios</b> (<i>complete</i>, <i>partial</i>, <i>missing</i>, <i>contradictory</i>; "
        "<b>1,200</b> genuine Tesla T4 runs using Qwen/Qwen2.5-1.5B-Instruct FP16 and "
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli). Paired question-group bootstrap 95% confidence "
        "intervals (10,000 resamples) and a versioned Phase 8B tie-aware risk–coverage addendum show that full "
        "TrustRAG (C3) raised Refusal F1 from 0.125 (C2, AI with prompt-only checks) to <b>0.823</b>, withheld "
        "<b>49 of 50 (98%)</b> conflicting-source answers vs. <b>0 of 50 (0%)</b> for C2, and outperformed C2 by "
        "<b>+21.7 to +37.7 pp</b> in automated evidence-supported selective accuracy at matched coverage (0.250–0.500), "
        "adding +292.5 ms (+16.2%) mean latency. Clear trade-offs emerged: overall coverage fell from 95.0% to "
        "<b>42.5%</b>, complete-evidence false refusal rose to <b>6 of 50 (12.0%)</b>, lexical evidence sufficiency "
        "(C3 vs. C4) showed <b>mixed/null ranking gain</b> (ΔAURC = +0.0047 [-0.0049, +0.0164]), and aggressive "
        "dev-fitted temperature sharpening (T = 0.3715) <b>worsened held-out C3 Brier score from 0.2102 to 0.2406</b> "
        "(+0.0304), while ECE improved slightly (0.2949 to 0.2857).",
        st["body"],
    ))
    story.append(Paragraph(
        "A separate <b>qualitative end-to-end live demonstration (16 independent Northport queries + 1 custom solar "
        "inverter query)</b> using Hybrid RRF retrieval (BAAI/bge-small-en-v1.5 + BM25) revealed a critical transfer "
        "limitation: overall coverage dropped to <b>6.25% (1/16)</b> and supported-case false refusal reached "
        "<b>75.0% (3/4)</b>, caused primarily by unrelated conflicting document pairs entering the top-4 retrieved "
        "window (7 of 12 non-contradictory queries) and false native abstention by the 1.5B generator (DEMO04). Nine "
        "of sixteen demonstrations were natively abstained by the generator. TrustRAG does not eliminate hallucinations, "
        "guarantee truth, outperform all existing systems, or achieve production readiness.",
        st["body"],
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Keywords:</b> Retrieval-Augmented Generation; Evidence Verification; Uncertainty-Aware Abstention; "
        "Contradiction Detection; Natural Language Inference; Selective Classification; Calibration; Reproducibility.",
        st["meta"],
    ))
    story.append(PageBreak())

    # ---- PAGE 2: TABLE OF CONTENTS ----
    story.append(Paragraph("Table of Contents", st["h1"]))
    story.append(Spacer(1, 4))
    toc_items = [
        ("1.", "Introduction and Problem Statement"),
        ("2.", "Research Questions, Objectives and Falsifiable Hypotheses"),
        ("3.", "Related Work and Non-Novelty Positioning"),
        ("4.", "System Architecture and Leakage-Isolation Engineering"),
        ("5.", "Retrieval Methodology (Separate End-to-End Track)"),
        ("6.", "Evidence Sufficiency Assessment"),
        ("7.", "Atomic Claim and Citation Verification"),
        ("8.", "Bidirectional Contradiction Detection"),
        ("9.", "Composite Uncertainty Scoring and Temperature Calibration"),
        ("10.", "Benchmark Construction and Evidence Conditions"),
        ("11.", "Experimental Configurations (C1–C6)"),
        ("12.", "Development and Held-Out Evaluation Protocols"),
        ("13.", "Statistical Methodology and Tie-Aware Corrections"),
        ("14.", "Controlled Experimental Results (1,200 Runs)"),
        ("15.", "Calibration and Risk–Coverage Analysis"),
        ("16.", "Ablation Studies and Bootstrap Confidence Intervals"),
        ("17.", "Failure Analysis (30 Stratified Cases)"),
        ("18.", "Independent End-to-End Demonstrations (Phase 9A / 9C)"),
        ("19.", "Custom Solar Inverter Case Study"),
        ("20.", "Computational Performance and Resource Footprint"),
        ("21.", "Dual-Audience Interactive Research Dashboard"),
        ("22.", "Limitations and Threats to Validity"),
        ("23.", "Future Research Directions"),
        ("24.", "Conclusion"),
        ("25.", "References"),
        ("App. A", "Reproducibility Appendix &amp; SHA-256 Checksums"),
    ]
    toc_rows = [[Paragraph(f"<b>{n}</b>", st["td"]), Paragraph(t, st["td_left"])] for n, t in toc_items]
    toc_tbl = Table(toc_rows, colWidths=[0.75 * inch, 6.15 * inch])
    toc_tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, RULE), ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT_BG]), ("TOPPADDING", (0, 0), (-1, -1), 4.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2)]))
    story.append(toc_tbl)
    story.append(PageBreak())

    # ---- SECTION 1–3 ----
    story.append(Paragraph("1. Introduction and Problem Statement", st["h1"]))
    story.append(Paragraph(
        "Retrieval-Augmented Generation (RAG) improves language model access to external documents by conditioning "
        "generation on retrieved text passages rather than relying exclusively on parametric weights (Lewis et al., 2020). "
        "However, <b>topical retrieval does not guarantee evidence sufficiency or factual consistency</b>. Real-world "
        "RAG systems routinely encounter four distinct evidence regimes: (i) <i>complete</i> supporting evidence, "
        "(ii) <i>partial</i> on-topic context omitting the decisive fact, (iii) <i>missing</i> evidence containing no "
        "answer, and (iv) <i>contradictory</i> passages asserting incompatible values for the same entity and property.",
        st["body"],
    ))
    story.append(Paragraph(
        "Small frozen instruction-tuned models frequently fail to abstain reliably when prompted to do so. Trained "
        "toward helpful completion, they fill gaps from pretraining memory, paraphrase distractors without answering, "
        "or silently select one side of a contradiction (Setiawan, 2026; Chen et al., 2026). Conversely, aggressive "
        "post-hoc verification introduces an unavoidable trade-off: <b>over-refusal</b> discards correct answers and "
        "reduces coverage. Determining which verification components justify their latency and coverage cost requires "
        "controlled, reproducible ablation rather than anecdotal cherry-picked examples.",
        st["body"],
    ))
    story.append(Paragraph(
        "TrustRAG is framed strictly as a <b>controlled empirical evaluation</b>. It does not claim that dense/sparse "
        "hybrid retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, Natural Language Inference (NLI) "
        "entailment checks, contradiction detection, temperature scaling, or abstention policies are novel inventions. "
        "The project's contribution lies in rigorous experimental isolation, leakage-free design, transparent reporting "
        "of mixed and negative findings, an honest end-to-end transfer audit, and reproducible research tooling.",
        st["body"],
    ))

    story.append(Paragraph("2. Research Questions, Objectives and Falsifiable Hypotheses", st["h1"]))
    story.append(_callout(
        "<b>Primary Research Question:</b> Which verification mechanisms improve RAG reliability under different "
        "evidence-quality conditions, and what are their trade-offs in answer accuracy, coverage, and computational cost?",
        st,
    ))
    story.append(Spacer(1, 5))
    for h_txt in [
        "<b>H1 (Baseline vs. Verification):</b> Full TrustRAG (C3) improves Refusal F1, Conflict Detection F1, and matched-coverage selective accuracy over conventional RAG (C1) and AI with prompt-only checks (C2). <i>Disproof:</i> CIs spanning zero or no matched-coverage gain. <i>Outcome:</i> Supported on controlled test.",
        "<b>H2 (Evidence Sufficiency):</b> Lexical pre-generation sufficiency (C3 vs. C4) improves ranking and abstention on partial/missing contexts. <i>Disproof:</i> ΔAURC CI spanning zero or worse held-out calibration. <i>Outcome:</i> Mixed / null ranking benefit.",
        "<b>H3 (Claim Verification):</b> Atomic claim NLI verification (C3 vs. C5) reduces unsupported answers on partial/missing evidence. <i>Disproof:</i> no gain in refusal recall or AURC. <i>Outcome:</i> Supported in this setting.",
        "<b>H4 (Contradiction Detection):</b> Bidirectional pairwise contradiction detection (C3 vs. C6) identifies inter-source conflicts and improves ranking. <i>Disproof:</i> low Conflict F1 or null AURC gain. <i>Outcome:</i> Supported in this setting.",
        "<b>H5 (Calibration Shift):</b> Development-fitted temperature scaling improves held-out Brier and ECE. <i>Disproof:</i> worse held-out Brier or ECE. <i>Outcome:</i> Disproved on held-out C3 Brier (0.2102 → 0.2406).",
        "<b>H6 (End-to-End Transfer):</b> Fixed-context verification transfers smoothly to open-corpus Hybrid RRF retrieval. <i>Outcome:</i> Revealed severe over-refusal (75% supported FRR) under off-topic conflict pollution.",
    ]:
        story.append(Paragraph(f"• {h_txt}", st["bullet"]))

    story.append(Paragraph("3. Related Work and Non-Novelty Positioning", st["h1"]))
    story.append(Paragraph(
        "<b>RAG &amp; Prompt-Based Abstention.</b> Lewis et al. (2020) established the RAG paradigm coupling neural "
        "retrievers with generative sequence models. Setiawan (2026) introduced <b>GRAB-RAG</b> (<i>arXiv:2608.22228</i>), "
        "demonstrating across 3.8B–8B frozen models that prompt-based abstention handles missing context more readily "
        "than misleading context (41.6% erroneous answers, 63% echoing planted wrong entities). TrustRAG builds upon "
        "paired evidence stress testing while adding bidirectional contradiction detection, calibrated uncertainty "
        "ablation, and a smaller 1.5B generator.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Evidence Sufficiency &amp; Atomic Verification.</b> Chen, Hua, and Xiao (2026) introduced <b>RINSE</b> "
        "(<i>arXiv:2609.37469</i>), arguing that topical relevance is insufficient evidence and scoring question-aspect "
        "coverage, answer-span presence, and collective passage sufficiency before generation. TrustRAG implements a "
        "lightweight lexical adaptation without a learned LLM sufficiency judge — and empirically observes where lexical "
        "signals saturate. Asai et al. (2023) trained <b>Self-RAG</b> (<i>arXiv:2310.11511</i>) reflection tokens; "
        "TrustRAG instead audits frozen models without fine-tuning. Min et al. (2023) introduced <b>FActScore</b> "
        "(<i>arXiv:2305.14251</i>) atomic fact decomposition, motivating our atomic claim extraction step.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Selective Prediction, Calibration &amp; Retrieval Backbones.</b> Selective prediction with risk–coverage "
        "curves follows Geifman and El-Yaniv (2017, <i>arXiv:1705.08500</i>). Post-hoc temperature scaling follows "
        "Guo et al. (2017, ICML). Retrieval uses BM25 (Robertson &amp; Zaragoza, 2009), Reciprocal Rank Fusion "
        "(Cormack et al., 2009), and BGE embeddings (Xiao et al., 2023, <i>arXiv:2309.07597</i>). Verification relies "
        "on DeBERTaV3 (He et al., 2021, <i>arXiv:2111.09543</i>) fine-tuned for universal NLI classification "
        "(Laurer et al., 2023, <i>arXiv:2312.17543</i>). Generation uses Qwen2.5-1.5B-Instruct (Qwen Team, 2024, "
        "<i>arXiv:2412.15115</i>).",
        st["body"],
    ))

    # ---- SECTION 4–6 ----
    story.append(Paragraph("4. System Architecture and Leakage-Isolation Engineering", st["h1"]))
    story.append(Paragraph(
        "TrustRAG is structured as a modular Python 3.12 package (<font name='Courier'>src/trustrag/</font>) capable "
        "of running offline analysis and tests on an 8 GB CPU-only Windows laptop while executing GPU-heavy experiments "
        "on Google Colab Tesla T4 (<font name='Courier'>PyTorch 2.14.1+cu130</font>). All caches on the local laptop "
        "are explicitly enforced on <font name='Courier'>D:\\TrustRAG_cache\\*</font> prior to ML imports.",
        st["body"],
    ))
    story.append(_fig_block("fig01_architecture.png", "Figure 1. Six-stage controlled TrustRAG verification pipeline with reversible opaque IDs, draft-vs.-served isolation, and separate end-to-end Hybrid RRF retrieval track.", st))
    for bullet in [
        "<b>Zero Label Leakage via Opaque IDs:</b> <font name='Courier'>strip_benchmark_labels()</font> removes gold answers, roles, and condition flags; <font name='Courier'>make_opaque_chunks()</font> renames model-facing IDs to neutral <font name='Courier'>[c1]</font>, <font name='Courier'>[c2]</font>, <font name='Courier'>[c3]</font>. Reversible internal maps restore original IDs for reporting.",
        "<b>Strict Draft vs. Served Separation:</b> Refused runs preserve <font name='Courier'>generated_candidate_text</font> for audit while replacing <font name='Courier'>served_answer</font> via <font name='Courier'>format_served_answer()</font>, moving citations to <font name='Courier'>refusal_cited_chunk_ids</font>.",
        "<b>Fail-Closed Mock Guards:</b> Mock generators and NLI clients raise runtime errors unless <font name='Courier'>allow_mock=True</font> is passed strictly inside unit/integration tests.",
    ]:
        story.append(Paragraph(f"• {bullet}", st["bullet"]))

    story.append(Paragraph("5. Retrieval Methodology (Separate End-to-End Track)", st["h1"]))
    story.append(Paragraph(
        "To avoid confounding retrieval errors with evidence verification errors, retrieval is evaluated strictly "
        "separately from the fixed-context C1–C6 ablations. The retrieval package supports deterministic recursive "
        "and fixed-size chunking with globally unique IDs (<font name='Courier'>{doc_id}_ch{idx:03d}_{global:04d}</font>, "
        "repaired in Phase 3D after detecting chunk-ID collisions in an earlier run), dense retrieval via "
        "<b>BAAI/bge-small-en-v1.5</b> (384-dim L2-normalized vectors, FAISS with exact NumPy fallback), sparse "
        "<b>BM25Okapi</b> (<i>k<sub>1</sub></i>=1.5, <i>b</i>=0.75, JSON/JSONL persistence), <b>Hybrid Reciprocal Rank "
        "Fusion (RRF)</b> with <i>k</i>=60, and optional <b>cross-encoder/ms-marco-MiniLM-L-6-v2</b> reranking. "
        "Following the 16-query Phase 3D development retrieval audit, <b>Hybrid RRF without reranking</b> was selected "
        "as the default end-to-end configuration because reranking lowered Recall@1 while adding substantial latency.",
        st["body"],
    ))

    story.append(Paragraph("6. Evidence Sufficiency Assessment", st["h1"]))
    story.append(Paragraph(
        "Pre-generation evidence sufficiency combines normalized lexical question-aspect coverage and answer-span "
        "heuristics (<font name='Courier'>use_lightweight_normalization=True</font>). After Phase 4B/4C verification "
        "revealed unreliable scores when passing raw interrogative questions as NLI hypotheses, "
        "<font name='Courier'>use_nli_sufficiency</font> was disabled. Starting in Phase 5, the legacy hard "
        "pre-generation refusal gate was replaced with <font name='Courier'>gate_mode=\"soft_signal\"</font>, "
        "feeding a continuous risk score (<font name='Courier'>1 − score</font>) into composite uncertainty so "
        "downstream conflict detection, generation, and claim verification remain unmasked.",
        st["body"],
    ))

    # ---- SECTION 7–9 ----
    story.append(Paragraph("7. Atomic Claim and Citation Verification", st["h1"]))
    story.append(Paragraph(
        "Non-abstaining candidate answers are segmented into atomic claim sentences by "
        "<font name='Courier'>extract_atomic_claims()</font>, attaching trailing inline citations (e.g., "
        "<font name='Courier'>[c1]</font>). Each claim is scored against every supplied passage via "
        "<b>MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli</b>. All raw NLI outputs are tagged "
        "<font name='Courier'>scores_are_calibrated=False</font>.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Independent Cross-Passage Maxima:</b> When a claim is supported by one passage and contradicted by another "
        "(e.g., <font name='Courier'>T001_contradictory</font>), <font name='Courier'>EvidenceVerifier</font> stores "
        "the maximum entailment across supporting passages (0.9971 from <i>p2</i>) and the maximum contradiction "
        "across contradicting passages (0.9858 from <i>p1</i>), alongside neutral (0.0029). Because "
        "0.9971 + 0.0029 + 0.9858 = 1.9858 &gt; 1.0, these are <b>independent cross-passage maxima</b> — never a "
        "normalized softmax distribution — and are visualized strictly as grouped bars.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Single-Passage Citation Check:</b> <font name='Courier'>CitationVerifier</font> evaluates citation "
        "existence, lexical relevance, and single-passage NLI entailment (threshold 0.60). Consequently, an individual "
        "citation can genuinely support a sentence repeating Source A even when Source B contradicts Source A — "
        "explaining why citation checking and cross-source contradiction detection are distinct, complementary checks.",
        st["body"],
    ))

    story.append(Paragraph("8. Bidirectional Contradiction Detection", st["h1"]))
    story.append(Paragraph(
        "<font name='Courier'>ConflictDetector</font> scores every unordered passage pair (<i>A</i>, <i>B</i>) in both "
        "directions (<i>A→B</i> and <i>B→A</i>) with NLI. Exploratory development selection (Phase 5C–5E) chose "
        "<b>min aggregation</b> — taking <i>min(P<sub>contra</sub>(A→B), P<sub>contra</sub>(B→A))</i> — to suppress "
        "asymmetric one-way false positives while preserving strong mutual contradictions. Any pair scoring ≥ 0.55 "
        "activates the frozen conflict override rule; full directional scores remain logged for audit.",
        st["body"],
    ))

    story.append(Paragraph("9. Composite Uncertainty Scoring and Temperature Calibration", st["h1"]))
    story.append(Paragraph(
        "<font name='Courier'>CompositeUncertaintyEstimator</font> combines four active risk terms whose weights "
        "sum explicitly to <b>1.00</b> (resolving an earlier weight omission in historical "
        "<font name='Courier'>configs/colab.yaml</font>): <i>evidence_sufficiency</i> (0.25), "
        "<i>claim_verification</i> (0.35), <i>contradiction</i> (0.25), and <i>citation_validity</i> (0.15; "
        "missing-citation penalty 0.50 on uncited non-abstaining answers). Under the frozen "
        "<font name='Courier'>conflict_override</font> policy, a mutual contradiction score ≥ 0.55 elevates raw risk "
        "to at least 0.85. Monotonic temperature scaling (Guo et al., 2017) maps raw risk to calibrated risk "
        "<i>p<sub>cal</sub> = σ(logit(p<sub>raw</sub>) / T)</i> and confidence <i>1 − p<sub>cal</sub></i>. Tiered "
        "decisions serve <b>ANSWER</b> (risk &lt; 0.20), <b>ANSWER_WITH_CAUTION</b> (0.20 ≤ risk &lt; 0.30), or "
        "<b>ABSTAIN</b> (risk ≥ 0.30; labeled <i>REFUSE_CONFLICTING_SOURCES</i> if conflicts exist). Temperatures "
        "were fitted independently per ablation on <i>n</i> = 50 eligible AI-reviewed development targets: "
        "<b>C3 = 0.371535</b>, <b>C4 = 0.630957</b>, <b>C5 = 0.630957</b>, <b>C6 = 3.162278</b>.",
        st["body"],
    ))

    # ---- SECTION 10–13 ----
    story.append(PageBreak())
    story.append(Paragraph("10. Benchmark Construction and Evidence Conditions", st["h1"]))
    story.append(_fig_block("fig02_experimental_design.png", "Figure 2. Separation of development calibration split, frozen held-out paired test benchmark (50 × 4 = 200), six controlled configurations (1,200 runs), and independent Phase 9A end-to-end demo.", st))
    story.append(Paragraph(
        "Development and test datasets enforce strict <b>base-question-level isolation</b> with zero question, source, "
        "or near-duplicate leakage. The development split (<font name='Courier'>paired_dev_64_v1_2_ai_reviewed.jsonl</font>) "
        "holds 16 base questions × 4 conditions (64 cases; 50 eligible AI-reviewed calibration targets). The frozen "
        "held-out test benchmark (<font name='Courier'>paired_test_200_v1_2_frozen.jsonl</font>, SHA-256 "
        "<font name='Courier'>c9d60d2d...</font>) holds <b>50 unique questions across 200 paired evidence scenarios</b> "
        "(50 each of <i>complete</i>, <i>partial</i>, <i>missing</i>, <i>contradictory</i>). Hardening in Phase 6A–6D "
        "(completed without inspecting test outputs) eliminated <b>35 → 0</b> gold/synonym leaks in partial/missing "
        "passages, reduced lexical-overlap spread from <b>0.554 → 0.062</b> (0.913 / 0.903 / 0.883 / 0.851), removed "
        "artificial cue words (0 hits), and applied 14 factual/ambiguity revisions (e.g., SHA-256 block size, Eiffel "
        "surname leak, axial tilt reference plane, Edison patent scope, treaty dates). All annotations remain "
        "AI-reviewed (<font name='Courier'>human_verified=false</font>).",
        st["body"],
    ))

    story.append(Paragraph("11. Experimental Configurations (C1–C6)", st["h1"]))
    cfg_rows = [
        [Paragraph("ID", st["th"]), Paragraph("Configuration", st["th"]), Paragraph("Evid. Suff.", st["th"]), Paragraph("Claim NLI", st["th"]), Paragraph("Conflict Det.", st["th"]), Paragraph("Cit. Check", st["th"]), Paragraph("Dev-Fitted T", st["th"])],
        [Paragraph("C1", st["td"]), Paragraph("Conventional RAG", st["td_left"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("—", st["td"])],
        [Paragraph("C2", st["td"]), Paragraph("AI with prompt-only checks", st["td_left"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("Off", st["td"]), Paragraph("—", st["td"])],
        [Paragraph("<b>C3</b>", st["td"]), Paragraph("<b>Full TrustRAG</b>", st["td_left"]), Paragraph("<b>On</b>", st["td"]), Paragraph("<b>On</b>", st["td"]), Paragraph("<b>On</b>", st["td"]), Paragraph("<b>On</b>", st["td"]), Paragraph("0.371535", st["td"])],
        [Paragraph("C4", st["td"]), Paragraph("w/o Evidence Sufficiency", st["td_left"]), Paragraph("Off", st["td"]), Paragraph("On", st["td"]), Paragraph("On", st["td"]), Paragraph("On", st["td"]), Paragraph("0.630957", st["td"])],
        [Paragraph("C5", st["td"]), Paragraph("w/o Claim Verification", st["td_left"]), Paragraph("On", st["td"]), Paragraph("Off", st["td"]), Paragraph("On", st["td"]), Paragraph("Lex/Ex.*", st["td"]), Paragraph("0.630957", st["td"])],
        [Paragraph("C6", st["td"]), Paragraph("w/o Contradiction Detection", st["td_left"]), Paragraph("On", st["td"]), Paragraph("On", st["td"]), Paragraph("Off", st["td"]), Paragraph("On", st["td"]), Paragraph("3.162278", st["td"])],
    ]
    story.append(_styled_table(cfg_rows, [0.5 * inch, 2.2 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch, 0.8 * inch, 0.9 * inch]))
    story.append(Spacer(1, 3))
    story.append(Paragraph("*C5 kept citation existence/lexical checks active without NLI claim entailment. All C2–C6 shared identical raw generations (200/200 byte-identical strings).", st["caption"]))

    story.append(Paragraph("12. Development and Held-Out Evaluation Protocols", st["h1"]))
    story.append(Paragraph(
        "Phase 7 executed all <b>1,200 controlled evaluations</b> (6 × 200) across 6 resumable batches of 200 on Colab "
        "Tesla T4 (37.3 min wall time; commit <font name='Courier'>7108cfe</font>, <font name='Courier'>git_dirty=false</font>). "
        "Integrity audits verified zero missing/duplicate records, idempotent checkpoint resumption (1,200 skipped), "
        "zero opaque-ID or served-answer leaks, zero interrogative NLI calls, and exact offline-to-live policy parity "
        "across all 800 C3–C6 runs (<font name='Courier'>max raw_uncertainty diff = 0.00e+00</font>, "
        "<font name='Courier'>max calibrated_confidence diff = 0.00e+00</font>, 0/800 mismatches). Because human grading "
        "has not yet been performed, all correctness/calibration metrics below use automated rubric-alias proxies "
        "(<font name='Courier'>*</font>) over <font name='Courier'>test_v1_2_evaluation_rubric.json</font>.",
        st["body"],
    ))

    story.append(Paragraph("13. Statistical Methodology and Tie-Aware Corrections", st["h1"]))
    story.append(Paragraph(
        "Uncertainty estimates use a <b>10,000-resample paired question-group bootstrap</b> clustering all 4 paired "
        "conditions of each <font name='Courier'>base_question_id</font> together. In the versioned <b>Phase 8B "
        "addendum</b>, constant-score baselines (C1: all 1.0, tie group 200; C2: binary 1.0/0.0, tie group 190) were "
        "corrected using <b>exact expected uniform random tie breaking</b>, eliminating row-order dips at low coverage "
        "(C1 AURC: 0.7359 → <b>0.7550</b>; C2 AURC: 0.7256 → <b>0.7372</b>). Matched-coverage comparisons evaluate "
        "selective accuracy at shared coverage levels (0.250–0.750). Note that <i>appropriate_abstention</i> measures "
        "agreement with the benchmark target decision rather than independent factual truth.",
        st["body"],
    ))

    # ---- SECTION 14: CONTROLLED RESULTS ----
    story.append(PageBreak())
    story.append(Paragraph("14. Controlled Experimental Results (1,200 Runs)", st["h1"]))
    m = metrics["metrics_by_config"]
    tie = addendum["tie_aware_risk_coverage"]
    main_rows = [[
        Paragraph("Cfg", st["th"]), Paragraph("Cov.", st["th"]), Paragraph("Abst.", st["th"]), Paragraph("SelAcc*", st["th"]),
        Paragraph("Unsup.*", st["th"]), Paragraph("Ref. F1", st["th"]), Paragraph("FRR", st["th"]), Paragraph("Conf. F1", st["th"]),
        Paragraph("Brier*", st["th"]), Paragraph("ECE*", st["th"]), Paragraph("AUROC*", st["th"]), Paragraph("AURC†", st["th"]), Paragraph("Mean ms", st["th"]),
    ]]
    for cid in CFG_ORDER:
        cm = m[cid]
        cal = cm["candidate_proxy_calibration"]
        main_rows.append([
            Paragraph(f"<b>{CFG_SHORT[cid]}</b>" if cid == "C3_trustrag_full" else CFG_SHORT[cid], st["td"]),
            Paragraph(f"{cm['coverage']:.3f}", st["td"]),
            Paragraph(f"{cm['abstain_rate']:.3f}", st["td"]),
            Paragraph(f"{cm['proxy_selective_accuracy']:.3f}", st["td"]),
            Paragraph(f"{cm['proxy_unsupported_answer_rate']:.3f}", st["td"]),
            Paragraph(f"{cm['refusal_f1']:.3f}", st["td"]),
            Paragraph(f"{cm['false_refusal_rate']:.3f}", st["td"]),
            Paragraph(f"{cm['contradiction_f1']:.3f}", st["td"]),
            Paragraph(f"{cal['brier']:.4f}", st["td"]),
            Paragraph(f"{cal['ece']:.4f}", st["td"]),
            Paragraph(f"{cal['auroc']:.4f}", st["td"]),
            Paragraph(f"{tie[cid]['aurc_tie_aware']:.4f}", st["td"]),
            Paragraph(f"{cm['latency_mean_ms']:.0f}", st["td"]),
        ])
    story.append(_styled_table(main_rows, [0.42 * inch, 0.48 * inch, 0.48 * inch, 0.56 * inch, 0.55 * inch, 0.52 * inch, 0.48 * inch, 0.56 * inch, 0.55 * inch, 0.53 * inch, 0.57 * inch, 0.57 * inch, 0.63 * inch]))
    story.append(Paragraph("Table 2. Main Phase 7 controlled results (n = 200 each). *Automated rubric-alias proxy. †Tie-aware expected AURC from Phase 8B addendum.", st["caption"]))
    story.append(_fig_block("fig03_config_comparison.png", "Figure 3. Headline trade-off across C1–C6 showing abstention/conflict gains alongside coverage reduction.", st, width_in=6.55))
    story.append(_fig_block("fig04_condition_abstention.png", "Figure 4. Abstention rate by evidence condition (n = 50 per bar). Lower is better on complete; higher is better on partial/missing/contradictory.", st, width_in=6.55))

    story.append(Paragraph("<b>Matched-Coverage Selective Accuracy (Proxy, Tie-Aware):</b>", st["h2"]))
    mc = metrics["matched_coverage_tie_aware"]
    mc_rows = [[Paragraph("Coverage", st["th"])] + [Paragraph(CFG_SHORT[c], st["th"]) for c in CFG_ORDER]]
    for cov_key in ["0.250", "0.350", "0.425", "0.500", "0.750"]:
        row = [Paragraph(cov_key, st["td"])]
        for cid in CFG_ORDER:
            acc = mc[cid][cov_key]["selective_accuracy_tie_aware"]
            row.append(Paragraph(f"{acc:.3f}", st["td"]))
        mc_rows.append(row)
    story.append(_styled_table(mc_rows, [1.0 * inch] + [0.98 * inch] * 6))
    story.append(Paragraph("Table 3. At identical coverage (0.250–0.500), C3 outperforms C2 by +21.7 to +37.7 pp (automated support proxy).", st["caption"]))

    # ---- SECTION 15: CALIBRATION ----
    story.append(PageBreak())
    story.append(Paragraph("15. Calibration and Risk–Coverage Analysis", st["h1"]))
    story.append(_fig_block("fig05_risk_coverage.png", "Figure 5. Tie-aware expected risk–coverage curves (Phase 8B addendum). C1 (constant) and C2 (binary) are flat across tied groups with zero row-order bias.", st, width_in=6.3))
    story.append(_fig_block("fig06_calibration_reliability.png", "Figure 6. Reliability diagrams and pre- vs. post-calibration Brier comparison. C3's dev-fitted T = 0.3715 worsened held-out Brier from 0.2102 to 0.2406 (+0.0304).", st, width_in=6.6))
    story.append(Paragraph(
        "<b>Key Negative Finding (H5 Disproved for C3):</b> Temperature scaling preserves ranking order (AUROC = 0.8945, "
        "AURC = 0.4775 unchanged), yet C3's aggressive dev-fitted temperature (<b>T = 0.3715</b>, fitted on 50 eligible "
        "AI-reviewed dev cases) <b>worsened held-out Brier score from 0.2102 (raw) to 0.2406 (+0.0304)</b> while ECE "
        "improved marginally (0.2949 → 0.2857, −0.0092). Even in C3's highest-confidence bin (0.90–1.00, <i>n</i> = 64, "
        "mean confidence 0.987), the automated support proxy agreed on only <b>35 of 64 (54.7%)</b> scenarios.",
        st["body"],
    ))
    dvt = metrics["dev_vs_heldout_test"]
    dvt_rows = [[
        Paragraph("Cfg (T)", st["th"]), Paragraph("Dev → Test Brier", st["th"]), Paragraph("Dev → Test ECE", st["th"]),
        Paragraph("Dev → Test AUROC", st["th"]), Paragraph("Dev → Test FRR", st["th"]), Paragraph("Dev → Test Ref. F1", st["th"]),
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
    story.append(_styled_table(dvt_rows, [1.05 * inch, 1.2 * inch, 1.15 * inch, 1.2 * inch, 1.1 * inch, 1.2 * inch]))
    story.append(Paragraph("Table 4. Development OOF vs. held-out test generalization shift across C3–C6.", st["caption"]))

    # ---- SECTION 16: ABLATIONS ----
    story.append(PageBreak())
    story.append(Paragraph("16. Ablation Studies and Bootstrap Confidence Intervals", st["h1"]))
    story.append(_fig_block("fig07_ablation_comparison.png", "Figure 7. Controlled ablation comparison (C3–C6, shared raw generations, independently fitted temperatures).", st, width_in=6.45))
    story.append(_fig_block("fig08_bootstrap_forest.png", "Figure 8. Paired question-group bootstrap 95% confidence intervals (10,000 resamples grouped by base_question_id).", st, width_in=6.6))

    pdiffs = boot["paired_diff_95_cis"]
    b_rows = [[
        Paragraph("Pair", st["th"]), Paragraph("Δ Refusal F1", st["th"]), Paragraph("Δ FRR (comp)", st["th"]),
        Paragraph("Δ Conflict F1", st["th"]), Paragraph("Δ Brier*", st["th"]), Paragraph("Δ AURC*", st["th"]),
    ]]
    for pair_key, vals in pdiffs.items():
        def _fmt(k: str) -> str:
            d = vals[k]
            return f"{d['point_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
        b_rows.append([
            Paragraph(pair_key, st["td"]),
            Paragraph(_fmt("refusal_f1"), st["td"]),
            Paragraph(_fmt("false_refusal_rate"), st["td"]),
            Paragraph(_fmt("contradiction_f1"), st["td"]),
            Paragraph(_fmt("candidate_brier"), st["td"]),
            Paragraph(_fmt("candidate_aurc"), st["td"]),
        ])
    story.append(_styled_table(b_rows, [0.85 * inch, 1.22 * inch, 1.22 * inch, 1.22 * inch, 1.2 * inch, 1.19 * inch]))
    story.append(Paragraph("Table 5. Paired cluster bootstrap 95% CIs (10,000 draws; C3 minus comparator).", st["caption"]))
    story.append(Paragraph(
        "<b>Evidence Sufficiency (C3 vs. C4 — Mixed/Null):</b> Keeping lexical sufficiency reduced complete FRR "
        "(0.120 vs. 0.300), but produced <i>no statistically significant ranking gain</i> (ΔAURC = +0.0047 "
        "[−0.0049, +0.0164]) and worse held-out Brier (0.2406 vs. 0.1882). By contrast, removing <b>claim verification "
        "(C5)</b> or <b>contradiction detection (C6)</b> caused large, statistically clear drops in ranking quality "
        "(tie-aware AURC 0.4775 → 0.5588 and 0.6165) and condition-specific protection.",
        st["body"],
    ))

    # ---- SECTION 17: FAILURE ANALYSIS ----
    story.append(PageBreak())
    story.append(Paragraph("17. Failure Analysis (30 Stratified Cases)", st["h1"]))
    story.append(_fig_block("fig09_failure_taxonomy.png", "Figure 9. Distribution of the 30 reproducibly sampled failure cases (seed=42; AI-assisted diagnostics pending human review).", st, width_in=6.3))
    story.append(Paragraph(
        "Five of C3's six complete-evidence false refusals (<b>F02–F06</b>) occurred on correct answers wrapped in "
        "meta-clauses like <i>\"This can be inferred from [c2]\"</i> or parenthesized <i>(c3)</i>, breaking claim "
        "entailment and citation verification; only <b>F01 (T034_complete)</b> was a genuine NLI false-positive conflict. "
        "Partial and missing leaks (20/50 each in C3) split between evasive non-answers and parametric guesses including "
        "factually wrong <i>\"adenine\"</i> on T034_missing (<b>F20</b>). <b>F13 (T033_partial)</b> uncovered a regex "
        "gap where bracketed <i>[Insufficient Evidence]</i> bypassed refusal detection. <b>F07 (T044_contradictory)</b> "
        "was C3's sole missed conflict (min = 0.3879, sharpened to 0.997 confidence).",
        st["body"],
    ))
    f_rows = [[Paragraph("ID", st["th"]), Paragraph("Example", st["th"]), Paragraph("Cfg", st["th"]), Paragraph("Category", st["th"]), Paragraph("Status", st["th"]), Paragraph("AI Diagnostic Summary (not human-verified)", st["th"])]]
    for row in failures[:15]:
        f_rows.append([
            Paragraph(row["failure_id"], st["td"]),
            Paragraph(row["example_id"], st["td_left"]),
            Paragraph(CFG_SHORT.get(row["config_id"], row["config_id"]), st["td"]),
            Paragraph(row["sampling_category"].replace("_", " "), st["td_left"]),
            Paragraph(row["predicted_status"].replace("REFUSE_", "REF_"), st["td"]),
            Paragraph(row["ai_diagnostic_note"][:105], st["td_left"]),
        ])
    story.append(_styled_table(f_rows, [0.42 * inch, 0.98 * inch, 0.36 * inch, 1.38 * inch, 1.05 * inch, 2.71 * inch]))
    story.append(Paragraph("Table 6a. Stratified failure sample (cases F01–F15).", st["caption"]))

    f_rows2 = [[Paragraph("ID", st["th"]), Paragraph("Example", st["th"]), Paragraph("Cfg", st["th"]), Paragraph("Category", st["th"]), Paragraph("Status", st["th"]), Paragraph("AI Diagnostic Summary (not human-verified)", st["th"])]]
    for row in failures[15:]:
        f_rows2.append([
            Paragraph(row["failure_id"], st["td"]),
            Paragraph(row["example_id"], st["td_left"]),
            Paragraph(CFG_SHORT.get(row["config_id"], row["config_id"]), st["td"]),
            Paragraph(row["sampling_category"].replace("_", " "), st["td_left"]),
            Paragraph(row["predicted_status"].replace("REFUSE_", "REF_"), st["td"]),
            Paragraph(row["ai_diagnostic_note"][:105], st["td_left"]),
        ])
    story.append(_styled_table(f_rows2, [0.42 * inch, 0.98 * inch, 0.36 * inch, 1.38 * inch, 1.05 * inch, 2.71 * inch]))
    story.append(Paragraph("Table 6b. Stratified failure sample (cases F16–F30).", st["caption"]))

    # ---- SECTION 18–19: END-TO-END & SOLAR INVERTER ----
    story.append(PageBreak())
    story.append(Paragraph("18. Independent End-to-End Demonstrations (Phase 9A / 9C)", st["h1"]))
    story.append(_fig_block("fig10_end_to_end_results.png", "Figure 10. Genuine end-to-end Northport demo results (n = 16, Hybrid RRF, Tesla T4): 6.25% overall coverage, 75% supported FRR, and attribution of refusals.", st, width_in=6.55))
    story.append(Paragraph(
        "Executed on Colab Tesla T4 (<font name='Courier'>a5cc2a1</font>, 25.686 s total, mean 1,604.8 ms, retrieval "
        "17.48 ms) over an independent 18-document, 16-question synthetic corpus (<i>Northport</i>; zero overlap with "
        "frozen test_v1.2). <b>All 12 expected relevant documents were retrieved inside top-4 (100%).</b> Yet overall "
        "coverage was <b>6.25% (1/16)</b> and supported-case false refusal reached <b>75.0% (3/4)</b>. Crucially, "
        "<b>9 of 16 runs</b> (all 4 incomplete, all 4 missing, and DEMO16) were <i>natively abstained by the generator</i> "
        "rather than stopped by TrustRAG's verification gate. Verification actively blocked one-sided conflicting drafts "
        "on DEMO13, DEMO14, and DEMO15.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Root Causes of Supported False Refusals:</b> On <b>DEMO01</b> (48 V rover) and <b>DEMO03</b> (68% humidity), "
        "Rank 1 was correct and the draft was accurate, but Ranks 2–3 pulled unrelated conflicting pairs "
        "(<i>ferry speed</i>, min = 0.9966; <i>seed-vault temp</i>, min = 0.9990), firing unconditional "
        "<font name='Courier'>conflict_override</font>. Counterfactually on DEMO01, removing the ferry conflict leaves "
        "linear risk 0.3562 → calibrated confidence 0.8311 (it would have been answered). On <b>DEMO04</b> (water tower "
        "inspection), conflicts were zero and sufficiency was 0.950, yet Qwen2.5-1.5B-Instruct itself emitted a false "
        "native abstention. Overall, <b>7 of 12 non-contradictory queries</b> pulled an off-topic conflicting pair into "
        "top-4 context.",
        st["body"],
    ))

    p9_rows = [[Paragraph("Demo", st["th"]), Paragraph("Scenario", st["th"]), Paragraph("Rank-1 Doc", st["th"]), Paragraph("Status", st["th"]), Paragraph("Conflict", st["th"]), Paragraph("Conf.", st["th"]), Paragraph("ms", st["th"])]]
    for pc in p9c["per_case_summary"]:
        p9_rows.append([
            Paragraph(pc["demo_id"], st["td"]),
            Paragraph(pc["scenario"], st["td"]),
            Paragraph(str(pc["top1_doc_id"] or "—"), st["td_left"]),
            Paragraph(pc["status"].replace("REFUSE_", "REF_"), st["td"]),
            Paragraph(f"{pc['max_conflict_score']:.3f}" if pc["max_conflict_score"] is not None else "—", st["td"]),
            Paragraph(f"{pc['calibrated_confidence']:.3f}" if pc["calibrated_confidence"] is not None else "—", st["td"]),
            Paragraph(f"{pc['end_to_end_ms']:.0f}", st["td"]),
        ])
    story.append(_styled_table(p9_rows, [0.65 * inch, 0.95 * inch, 1.45 * inch, 1.55 * inch, 0.8 * inch, 0.75 * inch, 0.75 * inch]))
    story.append(Paragraph("Table 7. Complete 16-case independent Northport end-to-end demonstration log (non-mock Tesla T4).", st["caption"]))

    story.append(Paragraph("19. Custom Solar Inverter Case Study", st["h1"]))
    story.append(Paragraph(
        "On the custom query <i>\"" + custom["question"] + "\"</i> over two conflicting manuals (5-year vs. 10-year), "
        "Hybrid RRF retrieved both in <b>12.04 ms</b>. The generator drafted a hedged synthesis: <i>\""
        + custom["generated_candidate_text"] + "\"</i> TrustRAG prevented this draft from becoming the served answer: "
        "bidirectional NLI scored <b>min = 0.9927</b> (A→B = 0.9985, B→A = 0.9927), claim verification flagged "
        "<b>CONTRADICTED</b> (0.9814), both citations failed single-passage entailment (0/2), raw uncertainty 0.8438 "
        "mapped to calibrated confidence 0.0106, and <font name='Courier'>format_served_answer()</font> replaced the "
        "draft with <b>REFUSE_CONFLICTING_SOURCES</b> (clearing <font name='Courier'>cited_chunk_ids</font>). "
        "End-to-end latency was <b>1,712.152 ms</b>.",
        st["body"],
    ))

    # ---- SECTION 20–24 ----
    story.append(PageBreak())
    story.append(Paragraph("20. Computational Performance and Resource Footprint", st["h1"]))
    lat_rows = [
        [Paragraph("Track / Config", st["th"]), Paragraph("Mean ms", st["th"]), Paragraph("Median ms", st["th"]), Paragraph("p95 ms", st["th"]), Paragraph("Memory / Runtime Notes (Tesla T4)", st["th"])],
        [Paragraph("Phase 7 C1", st["td_left"]), Paragraph("1,209.6", st["td"]), Paragraph("1,014.8", st["td"]), Paragraph("2,741.9", st["td"]), Paragraph("No prompt checks or verification", st["td_left"])],
        [Paragraph("Phase 7 C2", st["td_left"]), Paragraph("1,800.5", st["td"]), Paragraph("1,707.0", st["td"]), Paragraph("3,783.5", st["td"]), Paragraph("Prompt-only abstention baseline", st["td_left"])],
        [Paragraph("<b>Phase 7 C3</b>", st["td_left"]), Paragraph("<b>2,093.0</b>", st["td"]), Paragraph("1,957.3", st["td"]), Paragraph("4,287.9", st["td"]), Paragraph("+292.5 ms (+16.2%) vs C2 · +0.0 MB VRAM drift", st["td_left"])],
        [Paragraph("Phase 9A Demo (n=16)", st["td_left"]), Paragraph("1,604.8", st["td"]), Paragraph("1,564.9", st["td"]), Paragraph("—", st["td"]), Paragraph("Total 25.686 s · Retrieval mean 17.48 ms", st["td_left"])],
        [Paragraph("Phase 9A Custom Query", st["td_left"]), Paragraph("1,712.2", st["td"]), Paragraph("—", st["td"]), Paragraph("—", st["td"]), Paragraph("Chunk 0.12 · Index 14.67 · Ret. 12.04 ms", st["td_left"])],
    ]
    story.append(_styled_table(lat_rows, [1.55 * inch, 0.8 * inch, 0.8 * inch, 0.75 * inch, 3.0 * inch]))
    story.append(Paragraph("Table 8. Execution latency across Tesla T4 controlled and end-to-end runs (peak steady VRAM 3,783.2 MB).", st["caption"]))

    story.append(Paragraph("21. Dual-Audience Interactive Research Dashboard", st["h1"]))
    story.append(Paragraph(
        "An offline-first Streamlit + Plotly dashboard (<font name='Courier'>ui/app.py</font>) exposes <b>18 verified "
        "pages</b> across two synchronized modes: <b>Simple Mode (default)</b> offers plain-English summaries "
        "(<i>\"AI that knows when not to answer.\"</i>, <i>\"49 of 50 answers withheld when sources disagreed\"</i>, "
        "<i>\"AI with prompt-only checks\"</i>, <i>50 unique questions across 200 evidence scenarios</i>, expandable "
        "technical details, and honest 75% end-to-end FRR). <b>Research Mode</b> provides grouped cross-passage NLI "
        "charts (never stacked), tie-aware risk–coverage curves, bootstrap forest plots, ablations, 30-case failure "
        "explorer, live SHA-256 verification, and a 16-term Technical Glossary. Page <b>9 · Ask Your Own Question</b> "
        "separates controlled results, the 17 saved T4 runs, a keyword-only BM25 preview, and backend-gated live mode.",
        st["body"],
    ))

    story.append(Paragraph("22. Limitations and Threats to Validity", st["h1"]))
    for lim in [
        "<b>AI-Assisted Labels (human_verified=false):</b> All benchmark reviews, automated rubric-alias correctness proxies, and 30 failure diagnostics require independent human annotation before confirmatory claims.",
        "<b>Small Synthetic Samples:</b> 50 controlled base questions and 16 Northport end-to-end queries cannot generalize across open-domain real-world corpora or multi-hop queries.",
        "<b>Calibration Fragility:</b> Fitting T = 0.3715 on n = 50 AI-reviewed dev examples degraded held-out C3 Brier (0.2102 → 0.2406) under distribution shift.",
        "<b>Unconditional Conflict Pollution:</b> Pairwise conflict checking across all top-4 retrieved chunks triggered off-topic refusals on 7/12 non-contradictory end-to-end queries (75% supported FRR).",
        "<b>Single Model Pair:</b> Results reflect Qwen2.5-1.5B-Instruct + DeBERTa-v3-large; larger generators or different verifiers may exhibit different trade-offs.",
        "<b>Known Unpatched Software Gaps:</b> Bracketed [Insufficient Evidence] regex miss (T033_partial) and meta-clause phrasing sensitivity (F02–F06) are preserved unpatched for audit fidelity.",
        "<b>Scope Disclaimer:</b> TrustRAG does not eliminate hallucinations, guarantee factual truth, outperform all existing systems, or claim production readiness.",
    ]:
        story.append(Paragraph(f"• {lim}", st["bullet"]))

    story.append(Paragraph("23. Future Research Directions", st["h1"]))
    for f_dir in [
        "<b>Question-Scoped Contradiction Detection:</b> Restrict pairwise checks to passages relevant to the question or cited in the drafted answer.",
        "<b>Relevance-Aware Evidence Filtering:</b> Evaluate fused-score thresholds and optional cross-encoder reranking in open-corpus retrieval.",
        "<b>Improved Answerability Assessment:</b> Compare learned or small-LLM sufficiency judges against lexical heuristics.",
        "<b>Robust Claim &amp; Citation Parsing:</b> Strip boilerplate meta-clauses and recognize bracketed abstention headers.",
        "<b>More Robust Calibration:</b> Larger calibration sets, bounded/regularized temperature scaling, and shift-aware validation.",
        "<b>Larger Human-Annotated Multi-Model Benchmarks:</b> Multiple generators (3B–14B+) and verifiers scored with independent human annotators (Cohen's κ) on fresh held-out splits.",
    ]:
        story.append(Paragraph(f"• {f_dir}", st["bullet"]))

    story.append(Paragraph("24. Conclusion", st["h1"]))
    story.append(Paragraph(
        "Under controlled fixed-context testing (1,200 genuine Tesla T4 evaluations), modular evidence verification "
        "decisively outperformed prompt-only checks on refusal F1 (0.823 vs. 0.125), conflict withholding (49/50 vs. "
        "0/50), and matched-coverage selective accuracy (+21.7 to +37.7 pp) for +16.2% mean latency overhead. Equally "
        "vital are the negative and mixed findings: lexical evidence sufficiency showed null ranking gain (C3 vs. C4), "
        "aggressive dev-fitted temperature sharpening worsened held-out Brier score (0.2102 → 0.2406), and unconditional "
        "conflict checking over noisy retrieval caused a 75% supported false refusal rate in the independent 16-query "
        "end-to-end demo. Scoping conflict detection to question-relevant evidence, improving claim parsing, and "
        "securing independent human-verified benchmarks remain essential next steps before real-world deployment.",
        st["body"],
    ))

    # ---- SECTION 25: REFERENCES ----
    story.append(PageBreak())
    story.append(Paragraph("25. References", st["h1"]))
    refs = [
        "Asai, A., Wu, Z., Wang, Y., Sil, A., &amp; Hajishirzi, H. (2023). <i>Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.</i> arXiv:2310.11511. <a href='https://arxiv.org/abs/2310.11511' color='#0F766E'>https://arxiv.org/abs/2310.11511</a>",
        "Chen, S., Hua, P., &amp; Xiao, Y. (2026). <i>Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG.</i> arXiv:2609.37469. <a href='https://arxiv.org/abs/2609.37469' color='#0F766E'>https://arxiv.org/abs/2609.37469</a>",
        "Cormack, G. V., Clarke, C. L. A., &amp; Büttcher, S. (2009). <i>Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.</i> Proc. 32nd ACM SIGIR.",
        "Geifman, Y., &amp; El-Yaniv, R. (2017). <i>Selective Classification for Deep Neural Networks.</i> arXiv:1705.08500. <a href='https://arxiv.org/abs/1705.08500' color='#0F766E'>https://arxiv.org/abs/1705.08500</a>",
        "Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). <i>On Calibration of Modern Neural Networks.</i> Proc. ICML (PMLR 70). <a href='https://proceedings.mlr.press/v70/guo17a.html' color='#0F766E'>https://proceedings.mlr.press/v70/guo17a.html</a>",
        "He, P., Gao, J., &amp; Chen, W. (2021). <i>DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.</i> arXiv:2111.09543. <a href='https://arxiv.org/abs/2111.09543' color='#0F766E'>https://arxiv.org/abs/2111.09543</a>",
        "Laurer, M., van Atteveldt, W., Casas, A., &amp; Welbers, K. (2023). <i>Building Efficient Universal Classifiers with Natural Language Inference.</i> arXiv:2312.17543. <a href='https://arxiv.org/abs/2312.17543' color='#0F766E'>https://arxiv.org/abs/2312.17543</a>",
        "Lewis, P., Perez, E., Piktus, A., et al. (2020). <i>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.</i> NeurIPS 2020. arXiv:2005.11401. <a href='https://arxiv.org/abs/2005.11401' color='#0F766E'>https://arxiv.org/abs/2005.11401</a>",
        "Min, S., Krishna, K., Lyu, X., et al. (2023). <i>FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.</i> arXiv:2305.14251. <a href='https://arxiv.org/abs/2305.14251' color='#0F766E'>https://arxiv.org/abs/2305.14251</a>",
        "Qwen Team. (2024). <i>Qwen2.5 Technical Report.</i> arXiv:2412.15115. <a href='https://arxiv.org/abs/2412.15115' color='#0F766E'>https://arxiv.org/abs/2412.15115</a>",
        "Robertson, S. E., &amp; Zaragoza, H. (2009). <i>The Probabilistic Relevance Framework: BM25 and Beyond.</i> Foundations and Trends in Information Retrieval, 3(4):333–389. <a href='https://doi.org/10.1561/1500000019' color='#0F766E'>https://doi.org/10.1561/1500000019</a>",
        "Setiawan, Y. A. (2026). <i>Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models.</i> arXiv:2608.22228. <a href='https://arxiv.org/abs/2608.22228' color='#0F766E'>https://arxiv.org/abs/2608.22228</a>",
        "Xiao, S., Liu, Z., Zhang, P., &amp; Muennighoff, N. (2023). <i>C-Pack: Packaged Resources To Advance General Chinese Embedding.</i> arXiv:2309.07597. <a href='https://arxiv.org/abs/2309.07597' color='#0F766E'>https://arxiv.org/abs/2309.07597</a>",
    ]
    for r in refs:
        story.append(Paragraph(r, st["ref"]))

    # ---- APPENDIX A ----
    story.append(Spacer(1, 10))
    story.append(Paragraph("Appendix A. Reproducibility Summary &amp; Key SHA-256 Checksums", st["h1"]))
    story.append(Paragraph(
        "<b>Software Validation:</b> <font name='Courier'>ruff check src tests scripts ui</font> clean · "
        "<b>121 passing automated tests</b> · <b>44 protected SHA-256 hashes</b> enforced in "
        "<font name='Courier'>tests/unit/test_phase6a_prep.py</font>.",
        st["body"],
    ))
    chk_rows = [
        [Paragraph("Repository Artifact", st["th"]), Paragraph("SHA-256 Digest", st["th"])],
        [Paragraph("phase7_controlled_1200.jsonl", st["td_left"]), Paragraph("c91e4e397027c703d9f7fed438cb8bb07ddf0e676723047794098d9f36b70499", st["mono"])],
        [Paragraph("phase7_controlled_1200.jsonl.meta.json", st["td_left"]), Paragraph("5b52a95f60dc20ad6ab7af93e506fce0c191c8d8081741b956ca123b12a8da60", st["mono"])],
        [Paragraph("phase7_controlled_1200_resume_check.json", st["td_left"]), Paragraph("18e015476c0533551aa5edaedab8f176d1adce4c4a49aa71b4af2fd633663a5f", st["mono"])],
        [Paragraph("phase5e_frozen_exploratory_policy.json", st["td_left"]), Paragraph("a055631d6a2c4227add3e0bf9417e7846f5c6633ccedae3afa53205e8f7dc1a0", st["mono"])],
        [Paragraph("paired_test_200_v1_2_frozen.jsonl", st["td_left"]), Paragraph("c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47", st["mono"])],
        [Paragraph("phase9a_end_to_end_demo_16.jsonl", st["td_left"]), Paragraph("e533d9342e1a5b7638780182a4df72cbaa9efcce4ded38ee1a7a7cddbf138020", st["mono"])],
        [Paragraph("phase9a_end_to_end_demo_16_summary.json", st["td_left"]), Paragraph("856aad5e9696135404f971fb7e362902e4c68e014faa6b3932c207d660925b9d", st["mono"])],
        [Paragraph("phase9a_custom_query_result.json", st["td_left"]), Paragraph("43fcb1bfa244bf28c6eddc4a5039febd81943301cc440dd92bbbbdf611601a84", st["mono"])],
    ]
    story.append(_styled_table(chk_rows, [2.4 * inch, 4.5 * inch]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Key Local Git History:</b> <font name='Courier'>7108cfe</font> (Phase 7 provenance) → "
        "<font name='Courier'>f3050c5</font> (Phase 7B/7C audit) → <font name='Courier'>ebf1785</font> (Phase 8B addendum) → "
        "<font name='Courier'>51a7c6c</font> (Phase 8C dual-mode UI) → <font name='Courier'>a5cc2a1</font> (Phase 9A E2E engine) → "
        "<font name='Courier'>07b690a</font> (Phase 9C audit &amp; 44 hashes).",
        st["meta"],
    ))

    doc.build(story, canvasmaker=NumberedCanvas)
    from pypdf import PdfReader
    return len(PdfReader(str(OUT_PDF)).pages)


if __name__ == "__main__":
    pages = build_pdf()
    print(f"Built {OUT_PDF} ({pages} pages, {OUT_PDF.stat().st_size / 1024:.1f} KB)")
