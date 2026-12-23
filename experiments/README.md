# TrustRAG Experiments

This directory houses reproducible experiment definitions, runner scripts, manual failure-analysis templates, and logged artifacts.

## Layout

- `configs/` — Versioned YAML manifests describing all 6 experimental configurations, dev-frozen thresholds, and adaptive retrieval runs (**tracked in Git**).
- `scripts/` — Benchmark, pilot, ablation, and bootstrap analysis runners (**tracked in Git**; added in Phase 2B–7).
- `templates/` — Blank manual failure-analysis template (`failure_analysis_template.csv`) and annotation rubric for ~30 failed cases (**tracked in Git**).
- `artifacts/` — Lightweight finalized reproducible research artifacts (environment freeze, run manifests, compact summary metrics, finalized annotation exports; **tracked in Git**; binaries/large files excluded).
- `results/` — In-progress checkpoints, bulky logs, and scratch outputs (**gitignored**).

## Reproducibility Rules

Every logged research run must record:
1. Git commit hash and timestamp
2. Exact resolved YAML configuration and hash
3. Random seed
4. Exact model identifiers (embedding, reranker, NLI verifier, generator + Ollama digest/tag)
5. Hardware summary (CPU, RAM, GPU/CUDA state, execution host: local vs. Colab) and resolved cache paths
6. Raw per-example predictions alongside aggregated metrics and paired bootstrap CIs grouped by `base_question_id`
7. `is_mock: false` (mock LLM outputs are strictly for software tests and must never appear in research artifacts)

No experimental metrics may be manually fabricated or populated before executing actual runs.
