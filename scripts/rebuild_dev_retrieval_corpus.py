"""Rebuild ONLY the dev retrieval corpus with globally unique deterministic chunk IDs.

Reads the existing untouched ``data/benchmarks/dev/paired_dev_64.jsonl`` and NEVER
opens or modifies ``data/benchmarks/test/paired_test_200.jsonl``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trustrag.evaluation.benchmark_validator import (  # noqa: E402
    build_retrieval_corpus_from_examples,
    load_benchmark_jsonl,
    validate_retrieval_corpus,
)


def main() -> None:
    dev_path = REPO_ROOT / "data" / "benchmarks" / "dev" / "paired_dev_64.jsonl"
    out_dir = dev_path.parent
    dev_examples = load_benchmark_jsonl(dev_path)

    chunks, queries = build_retrieval_corpus_from_examples(dev_examples)
    report = validate_retrieval_corpus(chunks, queries)
    if not report["valid"]:
        print("CORPUS VALIDATION FAILED:", report["errors"])
        raise SystemExit(1)

    corpus_path = out_dir / "dev_retrieval_corpus.jsonl"
    queries_path = out_dir / "dev_retrieval_queries.jsonl"
    report_path = out_dir / "dev_retrieval_corpus_validation.json"

    with corpus_path.open("w", encoding="utf-8") as fh:
        for ch in chunks:
            fh.write(ch.model_dump_json() + "\n")
    with queries_path.open("w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Rebuilt {corpus_path}: {report['num_chunks']} chunks, {report['num_unique_chunk_ids']} unique IDs")
    print(f"Rebuilt {queries_path}: {report['num_queries']} queries, {report['verified_relevant_mappings']} verified mappings")
    print(f"Saved validation report: {report_path} | valid={report['valid']}")


if __name__ == "__main__":
    main()
