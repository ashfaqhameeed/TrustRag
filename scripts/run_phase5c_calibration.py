"""Reproducible offline Phase 5C nested grouped-CV calibration runner.

Runs 100% OFFLINE on saved Phase 5B JSONL features (ZERO GPU, ZERO downloads,
ZERO held-out test access). Do NOT execute until approved by the researcher.

Usage:
    D:\\TrustRAG\\venv\\Scripts\\python.exe scripts\\run_phase5c_calibration.py \\
        --config configs\\calibration_phase5c.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from trustrag.uncertainty import (
    build_offline_feature_rows,
    run_nested_grouped_cv_calibration,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_from_manifest(config_path: str | Path) -> dict:
    cfg_path = Path(config_path)
    manifest = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["calibration"]

    features_path = Path(manifest["features_jsonl"])
    ann_path = Path(manifest["annotations_jsonl"])
    out_path = Path(manifest["output_json"])

    if "paired_test_200" in str(features_path) or "paired_test_200" in str(ann_path):
        raise ValueError("Refusing held-out test set in calibration runner.")

    runs = []
    for target in manifest["targets"]:
        for cid in manifest["ablation_configs"]:
            for c_agg in manifest["conflict_aggregations"]:
                rows, status_lbl = build_offline_feature_rows(
                    features_path,
                    ann_path,
                    config_id=cid,
                    conflict_agg=c_agg,
                    mode=manifest["mode"],
                )
                cv = run_nested_grouped_cv_calibration(
                    rows,
                    target_key=target,
                    mode=manifest["mode"],
                    methods=manifest["methods"],
                    aggregation_families=manifest["aggregation_families"],
                    conflict_override_grid=manifest["conflict_override_grid"],
                    threshold_grid=manifest["threshold_grid"],
                    n_outer_folds=int(manifest["n_outer_folds"]),
                    n_inner_folds=int(manifest["n_inner_folds"]),
                    seed=int(manifest["seed"]),
                )
                runs.append(
                    {
                        "config_id": cid,
                        "conflict_agg": c_agg,
                        "target_key": target,
                        "annotation_mode_status": status_lbl,
                        "cv": cv,
                    }
                )

    payload = {
        "phase": "5c_offline_exploratory_nested_grouped_cv_calibration",
        "executed_offline_no_gpu": True,
        "config_file": str(cfg_path),
        "config_sha256": _sha256(cfg_path),
        "features_sha256": _sha256(features_path),
        "annotations_sha256": _sha256(ann_path),
        "calibration_mode": manifest["mode"],
        "human_verified": manifest["mode"] == "confirmatory",
        "runs": runs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline Phase 5C calibration suite.")
    parser.add_argument(
        "--config",
        default="configs/calibration_phase5c.yaml",
        help="Path to calibration YAML manifest.",
    )
    args = parser.parse_args()
    payload = run_from_manifest(args.config)
    print(f"Saved {len(payload['runs'])} offline calibration CV runs (mode={payload['calibration_mode']}).")


if __name__ == "__main__":
    main()
