"""Offline diagnostic helpers for Phase 4C real-model dev v1.1 verification.

Checks:
- Citation format compliance after Phase 4B concrete ``[c1]`` prompt/parser fixes
  (literal placeholder detection, optional prefix normalization, opaque ID validity).
- Opaque model-facing ID leakage assertions.
- Full 64-case dev v1.1 evidence sufficiency evaluation (``use_nli_sufficiency=False``
  by default) with condition-level breakdowns.

Consumes dev-only examples and produces uncalibrated diagnostic outputs.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any, Sequence

from trustrag.generation.generator import (
    _CITATION_PATTERN,
    _PLACEHOLDER_IDS,
    _PREFIX_PATTERN,
    extract_citations,
)
from trustrag.schemas import BenchmarkExample
from trustrag.verification.evidence_sufficiency import EvidenceSufficiencyChecker

_OPAQUE_ID_RE = re.compile(r"^c\d+$")
_FORBIDDEN_ID_FRAGMENTS = (
    "complete",
    "partial",
    "missing",
    "contradictory",
    "dev_",
    "test_",
)


def inspect_citation_format(
    raw_text: str,
    valid_opaque_ids: Sequence[str],
) -> dict[str, Any]:
    """Audit raw LLM text for citation format compliance and placeholder leakage."""
    valid_set = set(valid_opaque_ids)
    raw_tokens = [m.strip() for m in _CITATION_PATTERN.findall(raw_text or "")]

    literal_placeholders: list[str] = []
    prefixed_tags: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if low.rstrip(":") in _PLACEHOLDER_IDS:
            literal_placeholders.append(tok)
            continue
        if _PREFIX_PATTERN.match(tok):
            stripped = _PREFIX_PATTERN.sub("", tok).strip()
            if not stripped or stripped.lower() in _PLACEHOLDER_IDS:
                literal_placeholders.append(tok)
            else:
                prefixed_tags.append(tok)

    normalized = extract_citations(raw_text or "")
    valid_cites = [c for c in normalized if c in valid_set]
    invalid_cites = [c for c in normalized if c not in valid_set]
    exact_format_only = (
        bool(normalized)
        and not literal_placeholders
        and not prefixed_tags
        and not invalid_cites
    )
    return {
        "raw_bracket_tokens": raw_tokens,
        "literal_placeholders_found": literal_placeholders,
        "prefixed_citations_found": prefixed_tags,
        "normalized_citations": normalized,
        "valid_opaque_citations": valid_cites,
        "invalid_or_hallucinated_citations": invalid_cites,
        "uses_exact_opaque_format_only": exact_format_only,
    }


def check_opaque_id_leakage(opaque_id_map: dict[str, str] | None) -> bool:
    """Return True if any model-facing opaque key leaks condition/split/source info."""
    if not opaque_id_map:
        return False
    for key in opaque_id_map.keys():
        if not _OPAQUE_ID_RE.match(key):
            return True
        low = key.lower()
        if any(frag in low for frag in _FORBIDDEN_ID_FRAGMENTS):
            return True
    return False


def evaluate_sufficiency_on_dev(
    checker: EvidenceSufficiencyChecker,
    dev_examples: Sequence[BenchmarkExample],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run pre-generation evidence sufficiency across dev-only examples.

    Enforces ``split == "dev"``, strips benchmark labels, assigns opaque IDs,
    and returns ``(summary_dict, per_case_records)``.
    """
    from trustrag.pipeline import make_opaque_chunks, strip_benchmark_labels

    records: list[dict[str, Any]] = []
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ex in dev_examples:
        if ex.split != "dev":
            raise ValueError(f"Refusing non-dev example {ex.example_id!r} (split={ex.split!r})")
        clean_chunks = strip_benchmark_labels(ex)
        opaque_chunks, _ = make_opaque_chunks(clean_chunks)
        res = checker.check(ex.question, opaque_chunks)
        rec = {
            "example_id": ex.example_id,
            "base_question_id": ex.base_question_id,
            "condition": ex.condition,
            "should_abstain_gold": ex.should_abstain,
            "score": res.score,
            "is_sufficient": res.is_sufficient,
            "question_coverage_score": res.question_coverage_score,
            "answer_span_score": res.answer_span_score,
            "nli_sufficiency_score": res.nli_sufficiency_score,
            "use_nli_sufficiency": checker.use_nli_sufficiency,
            "sufficiency_threshold": checker.sufficiency_threshold,
            "scores_are_calibrated": False,
            "latency_ms": res.latency_ms,
            "explanation": res.explanation,
        }
        records.append(rec)
        by_cond[ex.condition].append(rec)

    cond_summary: dict[str, Any] = {}
    for cond in ("complete", "partial", "missing", "contradictory"):
        rows = by_cond.get(cond, [])
        scores = [r["score"] for r in rows]
        suff_count = sum(1 for r in rows if r["is_sufficient"])
        cond_summary[cond] = {
            "count": len(rows),
            "sufficient_count": suff_count,
            "insufficient_count": len(rows) - suff_count,
            "sufficient_rate": round(suff_count / len(rows), 4) if rows else 0.0,
            "mean_score": round(statistics.mean(scores), 4) if scores else 0.0,
            "min_score": round(min(scores), 4) if scores else 0.0,
            "max_score": round(max(scores), 4) if scores else 0.0,
        }

    # Diagnostic spotlight for Phase 4/4B flagged questions
    spotlight_ids = ("D004", "D009", "D011")
    spotlight = {
        qid: [
            {
                "example_id": r["example_id"],
                "condition": r["condition"],
                "score": r["score"],
                "is_sufficient": r["is_sufficient"],
                "question_coverage_score": r["question_coverage_score"],
                "answer_span_score": r["answer_span_score"],
            }
            for r in records
            if r["base_question_id"] == qid
        ]
        for qid in spotlight_ids
    }

    summary = {
        "num_cases": len(records),
        "use_nli_sufficiency": checker.use_nli_sufficiency,
        "sufficiency_threshold_untuned": checker.sufficiency_threshold,
        "scores_are_calibrated": False,
        "by_condition": cond_summary,
        "spotlight": spotlight,
    }
    return summary, records
