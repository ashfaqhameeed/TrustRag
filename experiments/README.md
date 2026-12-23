# TrustRAG Experiments

This directory houses reproducible experiment definitions, runner scripts, and locally generated outputs.

## Layout

- `configs/` — Versioned YAML manifests describing baseline and ablation runs (tracked in Git).
- `scripts/` — Benchmark and ablation runner scripts (tracked in Git; added in Phase 7).
- `results/` — Raw JSON/CSV predictions, metrics tables, and generated plots (contents gitignored).

## Reproducibility Rules

Every logged experiment run should record:
1. Git commit hash and timestamp
2. Exact resolved YAML configuration
3. Random seed
4. Model identifiers (embedding, reranker, NLI verifier, generator)
5. Hardware summary (CPU/RAM/GPU)
6. Raw per-query predictions alongside aggregated metrics

No experimental metrics may be manually fabricated or populated before executing actual runs.
