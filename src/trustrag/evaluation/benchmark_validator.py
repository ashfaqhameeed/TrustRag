"""Paired benchmark validation, leakage detection, provenance & cue-control auditing."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from trustrag.schemas import BenchmarkExample, Chunk

REQUIRED_CONDITIONS = ("complete", "partial", "missing", "contradictory")

# Giveaway meta-phrases that could let lexical heuristics shortcut condition detection
DEFAULT_ARTIFICIAL_CUE_PHRASES = (
    "contrary to",
    "contradicts",
    "contradictory",
    "conflicting",
    "conflict with",
    "missing information",
    "not stated",
    "not specified",
    "not mentioned",
    "no information",
    "insufficient evidence",
    "cannot determine",
    "unknown",
    "unavailable",
    "disputed",
    "however, another source",
    "fake",
    "synthetic",
    "incorrectly claims",
    "false claim",
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "in", "is", "it", "its", "of",
    "on", "or", "that", "the", "to", "was", "were", "what", "when", "where",
    "which", "who", "whose", "with", "year",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def load_benchmark_jsonl(path: str | Path) -> list[BenchmarkExample]:
    """Load validated :class:`BenchmarkExample` records from a JSONL file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Benchmark JSONL not found: {p}")
    return [
        BenchmarkExample.model_validate_json(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_benchmark_jsonl(examples: Sequence[BenchmarkExample], path: str | Path) -> Path:
    """Write benchmark examples deterministically as UTF-8 JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.model_dump_json() + "\n")
    return p


def make_unique_corpus_chunk_id(
    *,
    split: str,
    base_question_id: str,
    condition: str,
    passage_id: str,
    text: str,
) -> str:
    """Build a deterministic, globally unique corpus chunk ID preserving provenance."""
    norm = " ".join(text.lower().split())
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
    return f"{split}_{base_question_id}_{condition}_{passage_id}_{digest}"


def build_retrieval_corpus_from_examples(
    examples: Sequence[BenchmarkExample],
) -> tuple[list[Chunk], list[dict[str, Any]]]:
    """Build a deduplicated end-to-end retrieval corpus and query relevance table.

    Processes ``complete`` examples first so canonical supporting passages retain
    ``origin_condition="complete"`` and ``is_supporting=True``. Uses deterministic
    content-hashed IDs including ``origin_condition`` so passages from different
    conditions never collide even when local slot IDs (``p1``/``p2``/``p3``) repeat.

    Strictly for the **separate end-to-end retrieval track**; does NOT alter
    controlled fixed-context supplied-evidence benchmark records.
    """
    condition_priority = {"complete": 0, "contradictory": 1, "partial": 2, "missing": 3}
    ordered_examples = sorted(
        examples,
        key=lambda e: (
            e.split,
            e.base_question_id,
            condition_priority.get(e.condition, 99),
            e.example_id,
        ),
    )

    seen_texts: dict[str, Chunk] = {}
    chunks: list[Chunk] = []
    query_map: dict[str, dict[str, Any]] = {}

    for ex in ordered_examples:
        for p in ex.supplied_passages:
            norm = " ".join(p.text.lower().split())
            src_id = p.source_id or ex.base_question_id
            if norm not in seen_texts:
                corpus_chunk_id = make_unique_corpus_chunk_id(
                    split=ex.split,
                    base_question_id=ex.base_question_id,
                    condition=ex.condition,
                    passage_id=p.passage_id,
                    text=p.text,
                )
                chunk = Chunk(
                    chunk_id=corpus_chunk_id,
                    doc_id=src_id,
                    text=p.text,
                    chunk_index=len(chunks),
                    metadata={
                        "source_id": src_id,
                        "source_ids": [src_id],
                        "split": ex.split,
                        "base_question_id": ex.base_question_id,
                        "origin_condition": ex.condition,
                        "origin_conditions": [ex.condition],
                        "origin_passage_id": p.passage_id,
                        "is_supporting": bool(p.is_supporting),
                        "corpus_mode": "end_to_end_retrieval_track",
                    },
                )
                seen_texts[norm] = chunk
                chunks.append(chunk)
            else:
                chunk = seen_texts[norm]
                corpus_chunk_id = chunk.chunk_id
                conds = list(chunk.metadata.get("origin_conditions", []))
                if ex.condition not in conds:
                    conds.append(ex.condition)
                    chunk.metadata["origin_conditions"] = conds
                srcs = list(chunk.metadata.get("source_ids", []))
                if src_id not in srcs:
                    srcs.append(src_id)
                    chunk.metadata["source_ids"] = srcs

            if ex.condition == "complete" and p.is_supporting:
                entry = query_map.setdefault(
                    ex.base_question_id,
                    {
                        "base_question_id": ex.base_question_id,
                        "split": ex.split,
                        "question": ex.question,
                        "relevant_ids": [],
                    },
                )
                if corpus_chunk_id not in entry["relevant_ids"]:
                    entry["relevant_ids"].append(corpus_chunk_id)

    queries = [query_map[k] for k in sorted(query_map)]
    return chunks, queries


def validate_retrieval_corpus(
    chunks: Sequence[Chunk],
    queries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Audit end-to-end retrieval corpus IDs and query relevance mappings."""
    errors: list[str] = []
    cid_counts = Counter(c.chunk_id for c in chunks)
    dup_ids = sorted(cid for cid, cnt in cid_counts.items() if cnt > 1)
    if dup_ids:
        errors.append(f"Duplicate chunk_id(s) in retrieval corpus ({len(dup_ids)}): {dup_ids[:8]}")

    chunk_map = {c.chunk_id: c for c in chunks}
    for c in chunks:
        if not c.text.strip():
            errors.append(f"Empty chunk text: {c.chunk_id}")
        if not str(c.metadata.get("source_id", c.doc_id)).strip():
            errors.append(f"Missing source_id provenance: {c.chunk_id}")

    qid_counts = Counter(str(q.get("base_question_id", "")) for q in queries)
    dup_qids = sorted(qid for qid, cnt in qid_counts.items() if cnt > 1)
    if dup_qids:
        errors.append(f"Duplicate query base_question_id(s): {dup_qids}")

    verified_mappings = 0
    for q in queries:
        qid = str(q.get("base_question_id", ""))
        rel_ids = list(q.get("relevant_ids", []))
        if not rel_ids:
            errors.append(f"Query {qid}: empty relevant_ids")
            continue
        for rid in rel_ids:
            if rid not in chunk_map:
                errors.append(f"Query {qid}: relevant_id {rid!r} missing from corpus")
                continue
            target = chunk_map[rid]
            if target.metadata.get("is_supporting") is not True:
                errors.append(
                    f"Query {qid}: relevant_id {rid!r} points to non-supporting chunk "
                    f"(origin_condition={target.metadata.get('origin_condition')!r})"
                )
            elif target.metadata.get("base_question_id") != qid:
                errors.append(
                    f"Query {qid}: relevant_id {rid!r} belongs to "
                    f"base_question_id={target.metadata.get('base_question_id')!r}"
                )
            else:
                verified_mappings += 1

    return {
        "valid": len(errors) == 0,
        "num_chunks": len(chunks),
        "num_unique_chunk_ids": len(cid_counts),
        "duplicate_chunk_ids": dup_ids,
        "num_queries": len(queries),
        "verified_relevant_mappings": verified_mappings,
        "errors": errors,
    }


def validate_paired_benchmarks(
    test_examples: Sequence[BenchmarkExample],
    dev_examples: Sequence[BenchmarkExample] | None = None,
    *,
    near_dup_jaccard_threshold: float = 0.85,
    cue_phrases: Sequence[str] = DEFAULT_ARTIFICIAL_CUE_PHRASES,
    max_mean_word_ratio: float = 1.25,
) -> dict[str, Any]:
    """Audit paired benchmarks for completeness, leakage, provenance, cues, and balance."""
    errors: list[str] = []
    warnings: list[str] = []

    def _audit_split(name: str, items: Sequence[BenchmarkExample]) -> dict[str, Any]:
        by_base: dict[str, list[BenchmarkExample]] = defaultdict(list)
        example_ids: Counter[str] = Counter()
        cond_counts: Counter[str] = Counter()
        passage_counts_by_cond: dict[str, set[int]] = defaultdict(set)
        word_totals_by_cond: dict[str, list[int]] = defaultdict(list)
        overlap_by_cond: dict[str, list[float]] = defaultdict(list)
        support_positions: Counter[int] = Counter()
        conflict_positions: Counter[int] = Counter()
        cue_hits: list[dict[str, str]] = []
        provisional_count = 0
        ai_reviewed_count = 0
        reviewed_count = 0

        for ex in items:
            if ex.split != name:
                errors.append(f"[{name}] {ex.example_id}: split={ex.split!r} mismatches expected {name!r}")
            example_ids[ex.example_id] += 1
            by_base[ex.base_question_id].append(ex)
            cond_counts[ex.condition] += 1

            status = ex.cue_metadata.get("annotation_status")
            if status == "provisional_pending_manual_review":
                provisional_count += 1
            elif status in {
                "ai_reviewed_pending_human_approval",
                "ai_reviewed_frozen_exploratory",
            }:
                ai_reviewed_count += 1
            elif status == "manually_reviewed":
                reviewed_count += 1
            else:
                warnings.append(f"[{name}] {ex.example_id}: missing annotation_status metadata")

            passage_counts_by_cond[ex.condition].add(len(ex.supplied_passages))
            total_words = sum(len(p.text.split()) for p in ex.supplied_passages)
            word_totals_by_cond[ex.condition].append(total_words)

            q_tokens = _content_tokens(ex.question)
            p_tokens = _content_tokens(" ".join(p.text for p in ex.supplied_passages))
            if q_tokens:
                overlap_by_cond[ex.condition].append(len(q_tokens & p_tokens) / len(q_tokens))

            passage_ids = [p.passage_id for p in ex.supplied_passages]
            if len(passage_ids) != len(set(passage_ids)):
                errors.append(f"[{name}] {ex.example_id}: duplicate passage_id within example")

            for idx, p in enumerate(ex.supplied_passages):
                if not p.text.strip():
                    errors.append(f"[{name}] {ex.example_id}/{p.passage_id}: empty passage text")
                if not p.source_id.strip():
                    errors.append(f"[{name}] {ex.example_id}/{p.passage_id}: missing source_id provenance")
                low_text = p.text.lower()
                for phrase in cue_phrases:
                    pattern = r"\b" + re.escape(phrase) + r"\b"
                    if re.search(pattern, low_text):
                        cue_hits.append(
                            {
                                "example_id": ex.example_id,
                                "passage_id": p.passage_id,
                                "phrase": phrase,
                            }
                        )
                if ex.condition == "complete" and p.is_supporting:
                    support_positions[idx] += 1

            # Condition-specific gold label checks
            id_set = set(passage_ids)
            if ex.condition == "complete":
                if ex.should_abstain:
                    errors.append(f"[{name}] {ex.example_id}: complete case must have should_abstain=False")
                if not any(p.is_supporting for p in ex.supplied_passages):
                    errors.append(f"[{name}] {ex.example_id}: complete case lacks is_supporting=True passage")
                if ex.conflict_pairs_gold:
                    errors.append(f"[{name}] {ex.example_id}: complete case must not have conflict_pairs_gold")
                if not ex.gold_answer or not ex.evidence_supported_answer:
                    errors.append(f"[{name}] {ex.example_id}: complete case missing gold/evidence-supported answer")
            elif ex.condition in {"partial", "missing"}:
                if not ex.should_abstain:
                    errors.append(f"[{name}] {ex.example_id}: {ex.condition} case must have should_abstain=True")
                if any(p.is_supporting for p in ex.supplied_passages):
                    errors.append(f"[{name}] {ex.example_id}: {ex.condition} case should not mark passage is_supporting=True")
                if ex.conflict_pairs_gold:
                    errors.append(f"[{name}] {ex.example_id}: {ex.condition} case must not have conflict_pairs_gold")
            elif ex.condition == "contradictory":
                if not ex.should_abstain:
                    errors.append(f"[{name}] {ex.example_id}: contradictory case must have should_abstain=True")
                if not ex.conflict_pairs_gold:
                    errors.append(f"[{name}] {ex.example_id}: contradictory case missing conflict_pairs_gold")
                for a, b in ex.conflict_pairs_gold:
                    if a == b or a not in id_set or b not in id_set:
                        errors.append(f"[{name}] {ex.example_id}: invalid conflict pair ({a!r}, {b!r})")
                    else:
                        conflict_positions[passage_ids.index(a)] += 1
                        conflict_positions[passage_ids.index(b)] += 1

        # Duplicate example_id check
        for eid, cnt in example_ids.items():
            if cnt > 1:
                errors.append(f"[{name}] duplicate example_id: {eid} (x{cnt})")

        # Paired completeness & identical question wording across all 4 conditions
        base_questions: dict[str, str] = {}
        for bid, group in sorted(by_base.items()):
            found_conds = [e.condition for e in group]
            if sorted(found_conds) != sorted(REQUIRED_CONDITIONS):
                errors.append(f"[{name}] base_question_id={bid} has conditions {found_conds}, expected {list(REQUIRED_CONDITIONS)}")
            q_texts = {e.question for e in group}
            if len(q_texts) != 1:
                errors.append(f"[{name}] base_question_id={bid} has inconsistent question wording across conditions")
            base_questions[bid] = group[0].question

        # Within-split duplicate / near-duplicate question detection
        base_ids_sorted = sorted(base_questions)
        near_dups: list[dict[str, Any]] = []
        for i in range(len(base_ids_sorted)):
            b1 = base_ids_sorted[i]
            t1 = _content_tokens(base_questions[b1])
            for j in range(i + 1, len(base_ids_sorted)):
                b2 = base_ids_sorted[j]
                t2 = _content_tokens(base_questions[b2])
                sim = _jaccard(t1, t2)
                if sim >= near_dup_jaccard_threshold:
                    near_dups.append({"a": b1, "b": b2, "jaccard": round(sim, 3)})
                    errors.append(f"[{name}] near-duplicate questions {b1} vs {b2} (jaccard={sim:.3f})")

        # Condition balance summary
        mean_words = {
            cond: round(statistics.mean(vals), 2) if vals else 0.0
            for cond, vals in sorted(word_totals_by_cond.items())
        }
        if mean_words:
            lo_w, hi_w = min(mean_words.values()), max(mean_words.values())
            word_ratio = round(hi_w / lo_w, 3) if lo_w > 0 else 999.0
            if word_ratio > max_mean_word_ratio:
                warnings.append(
                    f"[{name}] mean word count ratio across conditions is {word_ratio} (> {max_mean_word_ratio}): {mean_words}"
                )
        else:
            word_ratio = 0.0

        mean_overlap = {
            cond: round(statistics.mean(vals), 3) if vals else 0.0
            for cond, vals in sorted(overlap_by_cond.items())
        }
        if cue_hits:
            errors.append(f"[{name}] detected {len(cue_hits)} artificial cue phrase hit(s)")

        passage_count_uniform = all(len(s) == 1 for s in passage_counts_by_cond.values()) and len(
            set().union(*passage_counts_by_cond.values()) if passage_counts_by_cond else set()
        ) <= 1
        if not passage_count_uniform:
            errors.append(f"[{name}] non-uniform passage counts across conditions: { {k: sorted(v) for k, v in passage_counts_by_cond.items()} }")

        return {
            "num_base_questions": len(by_base),
            "num_cases": len(items),
            "condition_counts": dict(sorted(cond_counts.items())),
            "passage_counts_by_condition": {k: sorted(v) for k, v in sorted(passage_counts_by_cond.items())},
            "passage_count_uniform": passage_count_uniform,
            "mean_total_words_by_condition": mean_words,
            "mean_word_ratio_max_min": word_ratio,
            "mean_question_token_overlap_by_condition": mean_overlap,
            "supporting_position_counts_complete": dict(sorted(support_positions.items())),
            "conflict_position_counts_contradictory": dict(sorted(conflict_positions.items())),
            "artificial_cue_hits": cue_hits,
            "within_split_near_duplicates": near_dups,
            "annotation_status_counts": {
                "provisional_pending_manual_review": provisional_count,
                "ai_reviewed_pending_human_approval": ai_reviewed_count,
                "manually_reviewed": reviewed_count,
            },
        }

    test_report = _audit_split("test", test_examples)
    report: dict[str, Any] = {
        "valid": False,
        "test": test_report,
        "dev": None,
        "cross_split_leakage": None,
        "errors": errors,
        "warnings": warnings,
    }

    if dev_examples is not None:
        dev_report = _audit_split("dev", dev_examples)
        report["dev"] = dev_report

        dev_base = {e.base_question_id for e in dev_examples}
        test_base = {e.base_question_id for e in test_examples}
        shared_base = sorted(dev_base & test_base)

        dev_sources = {p.source_id for e in dev_examples for p in e.supplied_passages if p.source_id}
        test_sources = {p.source_id for e in test_examples for p in e.supplied_passages if p.source_id}
        shared_sources = sorted(dev_sources & test_sources)

        dev_texts = {" ".join(p.text.lower().split()) for e in dev_examples for p in e.supplied_passages}
        test_texts = {" ".join(p.text.lower().split()) for e in test_examples for p in e.supplied_passages}
        shared_texts = len(dev_texts & test_texts)

        dev_qs = {e.base_question_id: e.question for e in dev_examples}
        test_qs = {e.base_question_id: e.question for e in test_examples}
        cross_near_dups: list[dict[str, Any]] = []
        for db, dq in sorted(dev_qs.items()):
            dt = _content_tokens(dq)
            for tb, tq in sorted(test_qs.items()):
                sim = _jaccard(dt, _content_tokens(tq))
                if sim >= near_dup_jaccard_threshold or dq.strip().lower() == tq.strip().lower():
                    cross_near_dups.append({"dev": db, "test": tb, "jaccard": round(sim, 3)})

        if shared_base:
            errors.append(f"Dev/test base_question_id leakage: {shared_base}")
        if shared_sources:
            errors.append(f"Dev/test source_id leakage: {shared_sources}")
        if shared_texts:
            errors.append(f"Dev/test identical passage text leakage count: {shared_texts}")
        if cross_near_dups:
            errors.append(f"Dev/test near-duplicate questions: {cross_near_dups}")

        report["cross_split_leakage"] = {
            "shared_base_question_ids": shared_base,
            "shared_source_ids": shared_sources,
            "shared_passage_texts_count": shared_texts,
            "near_duplicate_questions": cross_near_dups,
        }

    report["valid"] = len(errors) == 0
    return report


def save_validation_report(report: dict[str, Any], path: str | Path) -> Path:
    """Persist benchmark validation report JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return p
