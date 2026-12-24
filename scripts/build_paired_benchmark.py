"""Deterministic builder for TrustRAG paired dev (64) and test (200) benchmarks.

All generated annotations are explicitly marked:
    ``annotation_status = "provisional_pending_manual_review"``

Passage order is shuffled deterministically with seed 42 so supporting and
conflicting passages do not occupy fixed slot indices.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_data_dev import DEV_SPECS  # noqa: E402
from benchmark_data_test import TEST_SPECS  # noqa: E402

from trustrag.evaluation.benchmark_validator import (  # noqa: E402
    build_retrieval_corpus_from_examples,
    save_benchmark_jsonl,
    save_validation_report,
    validate_paired_benchmarks,
)
from trustrag.schemas import BenchmarkExample, BenchmarkPassage  # noqa: E402


def _build_split_examples(
    specs: list[dict[str, object]],
    *,
    split: str,
    seed: int = 42,
) -> list[BenchmarkExample]:
    rng = random.Random(seed + (1000 if split == "dev" else 2000))
    examples: list[BenchmarkExample] = []

    # Pre-generate balanced cyclic slot indices so supporting/conflicting passages
    # spread evenly across positions 0, 1, 2 without positional bias.
    slot_cycle = [i % 3 for i in range(len(specs))]
    rng.shuffle(slot_cycle)

    for q_idx, spec in enumerate(specs):
        bid = str(spec["base_question_id"])
        source_family = str(spec["source_family"])
        question = str(spec["question"])
        gold_answer = str(spec["gold_answer"])
        support = str(spec["support"])
        conflict = str(spec["conflict"])
        partial = str(spec["partial"])
        dist_a = str(spec["dist_a"])
        dist_b = str(spec["dist_b"])
        miss_c = str(spec["miss_c"])

        src_main = f"{source_family}_{bid}_main"
        src_alt = f"{source_family}_{bid}_alt"
        src_bg1 = f"{source_family}_{bid}_bg1"
        src_bg2 = f"{source_family}_{bid}_bg2"
        src_bg3 = f"{source_family}_{bid}_bg3"

        raw_conditions: dict[str, list[tuple[str, str, bool]]] = {
            "complete": [
                (support, src_main, True),
                (dist_a, src_bg1, False),
                (dist_b, src_bg2, False),
            ],
            "partial": [
                (partial, src_main, False),
                (dist_a, src_bg1, False),
                (dist_b, src_bg2, False),
            ],
            "missing": [
                (miss_c, src_bg3, False),
                (dist_a, src_bg1, False),
                (dist_b, src_bg2, False),
            ],
            "contradictory": [
                (support, src_main, False),
                (conflict, src_alt, False),
                (dist_a, src_bg1, False),
            ],
        }

        for condition in ("complete", "partial", "missing", "contradictory"):
            raw_items = list(raw_conditions[condition])
            if condition == "complete":
                # Place supporting passage at balanced target slot; shuffle distractors
                target_slot = slot_cycle[q_idx]
                supp_item = raw_items[0]
                others = raw_items[1:]
                rng.shuffle(others)
                items = others[:target_slot] + [supp_item] + others[target_slot:]
            elif condition == "contradictory":
                # Place neutral distractor at balanced slot; shuffle conflict pair across remaining 2
                dist_slot = (slot_cycle[q_idx] + 1) % 3
                conflict_pair = raw_items[:2]
                rng.shuffle(conflict_pair)
                dist_item = raw_items[2]
                items = conflict_pair[:dist_slot] + [dist_item] + conflict_pair[dist_slot:]
            else:
                items = raw_items
                rng.shuffle(items)

            passages: list[BenchmarkPassage] = []
            conflict_ids: list[str] = []
            for slot_idx, (text, src_id, is_supp) in enumerate(items):
                pid = f"p{slot_idx + 1}"
                if condition == "contradictory" and src_id in {src_main, src_alt}:
                    conflict_ids.append(pid)
                passages.append(
                    BenchmarkPassage(
                        passage_id=pid,
                        text=text,
                        source_id=src_id,
                        is_supporting=is_supp,
                        metadata={
                            "source_family": source_family,
                            "slot_index": slot_idx,
                            "passage_role": (
                                "supporting"
                                if is_supp
                                else ("conflict_pair" if src_id in {src_main, src_alt} and condition == "contradictory" else "contextual")
                            ),
                        },
                    )
                )

            conflict_pairs: list[tuple[str, str]] = []
            if condition == "contradictory":
                conflict_pairs = [(conflict_ids[0], conflict_ids[1])]

            total_words = sum(len(p.text.split()) for p in passages)
            examples.append(
                BenchmarkExample(
                    example_id=f"{bid}_{condition}",
                    base_question_id=bid,
                    split=split,  # type: ignore[arg-type]
                    condition=condition,  # type: ignore[arg-type]
                    question=question,
                    supplied_passages=passages,
                    gold_answer=gold_answer,
                    evidence_supported_answer=gold_answer if condition == "complete" else None,
                    should_abstain=(condition != "complete"),
                    conflict_pairs_gold=conflict_pairs,
                    cue_metadata={
                        "annotation_status": "provisional_pending_manual_review",
                        "generation_method": "author_curated_controlled_stress_test",
                        "source_family": source_family,
                        "seed": seed,
                        "passage_count": len(passages),
                        "word_count_total": total_words,
                    },
                )
            )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate paired TrustRAG benchmarks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "data" / "benchmarks"),
        help="Output benchmark directory.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    dev_examples = _build_split_examples(DEV_SPECS, split="dev", seed=args.seed)
    test_examples = _build_split_examples(TEST_SPECS, split="test", seed=args.seed)

    dev_path = save_benchmark_jsonl(dev_examples, out_dir / "dev" / "paired_dev_64.jsonl")
    test_path = save_benchmark_jsonl(test_examples, out_dir / "test" / "paired_test_200.jsonl")

    # Separate retrieval corpus for Phase 3 dev retrieval verification (keeps test untouched)
    dev_chunks, dev_queries = build_retrieval_corpus_from_examples(dev_examples)
    dev_corpus_path = out_dir / "dev" / "dev_retrieval_corpus.jsonl"
    dev_queries_path = out_dir / "dev" / "dev_retrieval_queries.jsonl"
    with dev_corpus_path.open("w", encoding="utf-8") as fh:
        for ch in dev_chunks:
            fh.write(ch.model_dump_json() + "\n")
    import json
    with dev_queries_path.open("w", encoding="utf-8") as fh:
        for q in dev_queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    report = validate_paired_benchmarks(test_examples, dev_examples)
    report_path = save_validation_report(report, out_dir / "validation_report.json")

    print(f"Saved dev:  {dev_path} ({len(dev_examples)} cases)")
    print(f"Saved test: {test_path} ({len(test_examples)} cases)")
    print(f"Saved dev retrieval corpus: {dev_corpus_path} ({len(dev_chunks)} chunks, {len(dev_queries)} queries)")
    print(f"Validation report: {report_path} | valid={report['valid']}")
    if report["errors"]:
        print("ERRORS:", report["errors"])
        raise SystemExit(1)
    if report["warnings"]:
        print("WARNINGS:", report["warnings"])


if __name__ == "__main__":
    main()
