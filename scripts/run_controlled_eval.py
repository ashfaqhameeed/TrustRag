"""CLI runner for frozen-policy C1-C6 controlled-evidence evaluation (Phase 6A/7).

Usage (Colab / GPU after human approval of hardened test benchmark):
    python scripts/run_controlled_eval.py \\
        --config configs/frozen_policy_phase5e.yaml \\
        --manifest experiments/configs/phase5e_frozen_exploratory_policy.json \\
        --benchmark data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl \\
        --checkpoint /content/drive/MyDrive/TrustRAG_runs/phase7_final/phase7_controlled_1200.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trustrag.config import load_config  # noqa: E402
from trustrag.evaluation.controlled_runner import (  # noqa: E402
    ABLATION_CONFIGS,
    ALL_SIX_CONFIGS,
    run_controlled_evaluation,
    write_resume_verification_artifact,
)
from trustrag.generation.llm_client import create_llm_client  # noqa: E402
from trustrag.verification.nli_backend import HuggingFaceNLIBackend, MockNLIBackend  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run/resume frozen-policy C1-C6 controlled-evidence evaluation."
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs/frozen_policy_phase5e.yaml"),
    )
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "experiments/configs/phase5e_frozen_exploratory_policy.json"),
    )
    parser.add_argument(
        "--benchmark",
        default=str(REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl"),
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Resumable JSONL checkpoint path.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(ALL_SIX_CONFIGS),
        choices=list(ALL_SIX_CONFIGS),
    )
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument(
        "--max-new-evaluations",
        type=int,
        default=None,
        help="Optional batch cap (e.g., 200) for resumable batch execution.",
    )
    parser.add_argument(
        "--resume-check-out",
        default=None,
        help="Optional JSON path to persist machine-readable resume verification stats.",
    )
    parser.add_argument("--allow-mock", action="store_true")
    parser.add_argument("--pilot-forbid-test-split", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, enforce_cache_env=True)
    llm = create_llm_client(cfg, allow_mock=args.allow_mock)
    needs_nli = any(c in ABLATION_CONFIGS for c in args.configs)

    nli = None
    if needs_nli:
        if args.allow_mock and cfg.generation.backend == "mock":
            nli = MockNLIBackend()
        else:
            nli = HuggingFaceNLIBackend(
                model_name=cfg.verification.nli_model,
                device=cfg.runtime.device,
                batch_size=min(cfg.runtime.nli_batch_size, 8),
            )

    sync_fn = None
    try:
        import torch

        if torch.cuda.is_available():
            sync_fn = torch.cuda.synchronize
    except Exception:
        pass

    try:
        if hasattr(llm, "load"):
            llm.load()
        if nli is not None and hasattr(nli, "load"):
            nli.load()
        result = run_controlled_evaluation(
            base_config=cfg,
            manifest_path=args.manifest,
            benchmark_path=args.benchmark,
            checkpoint_path=args.checkpoint,
            llm_client=llm,
            nli_backend=nli,
            configs=args.configs,
            max_examples=args.max_examples,
            max_new_evaluations=args.max_new_evaluations,
            allow_mock=args.allow_mock,
            pilot_forbid_test_split=args.pilot_forbid_test_split,
            continue_on_error=args.continue_on_error,
            sync_fn=sync_fn,
            repo_root=REPO_ROOT,
        )
        if args.resume_check_out:
            write_resume_verification_artifact(
                args.resume_check_out,
                run_result=result,
                completed_before=int(result["completed_before"]),
                checkpoint_path=args.checkpoint,
            )
        print(json.dumps(result, indent=2))
    finally:
        if nli is not None and hasattr(nli, "unload"):
            nli.unload()
        if hasattr(llm, "unload"):
            llm.unload()
        gc.collect()


if __name__ == "__main__":
    main()
