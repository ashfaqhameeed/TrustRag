"""Build a portable TrustRAG source-code ZIP for uploading to Google Colab.

Embeds ``TrustRAG/build_info.json`` containing exact Git commit provenance,
dirty flag, UTC timestamp, source version, and key config/benchmark SHA-256
fingerprints (read automatically by ``get_git_state()`` when ``.git/`` is absent).

Strictly excludes credentials, ``.env`` files, ``.git``, virtual environments,
caches, temporary files, bulky raw/processed/index data, and model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXCLUDED_DIR_NAMES = {
    ".git",
    "venv",
    ".venv",
    "env",
    "ENV",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    ".cache",
    "hf_cache",
    "TrustRAG_cache",
    "models",
    "mlruns",
    ".vscode",
    ".idea",
}

EXCLUDED_EXTENSIONS = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".key",
    ".pem",
    ".safetensors",
    ".gguf",
    ".onnx",
    ".pt",
    ".pth",
    ".bin",
    ".faiss",
    ".pkl",
    ".log",
    ".zip",
    ".tar",
    ".gz",
    ".parquet",
}

EXCLUDED_PREFIXES = (
    "data/raw/",
    "data/processed/",
    "data/indices/",
    "data/benchmarks/large/",
    "experiments/results/",
)

KEEP_RELATIVE_PATHS = {
    "data/raw/.gitkeep",
    "data/processed/.gitkeep",
    "data/indices/.gitkeep",
    "experiments/results/.gitkeep",
}

FINGERPRINT_REL_PATHS = (
    "configs/default.yaml",
    "configs/colab.yaml",
    "configs/frozen_policy_phase5e.yaml",
    "experiments/configs/phase5e_frozen_exploratory_policy.json",
    "data/benchmarks/dev/paired_dev_64_v1_2.jsonl",
    "data/benchmarks/test/paired_test_200.jsonl",
    "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl",
    "data/benchmarks/test/paired_test_200_v1_2_frozen.jsonl",
    "data/benchmarks/test/test_v1_2_evaluation_rubric.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_provenance_info(repo_root: Path) -> dict[str, Any]:
    """Collect exact Git commit, source version, and key SHA-256 fingerprints."""
    git_commit = "unknown"
    git_commit_full = "unknown"
    git_branch = "unknown"
    git_dirty: bool | None = None
    try:
        git_commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        git_commit_full = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        git_branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        dirty_out = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        git_dirty = bool(dirty_out)
    except Exception:
        pass

    fingerprints: dict[str, str] = {}
    for rel in FINGERPRINT_REL_PATHS:
        target = repo_root / rel
        if target.is_file():
            fingerprints[rel] = _sha256_file(target)

    return {
        "schema_version": "trustrag_build_info_v1",
        "source_version": "phase6d_frozen_v1_2",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_commit_full": git_commit_full,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "fingerprints_sha256": fingerprints,
    }


def should_include(rel_path: Path) -> bool:
    """Return True if ``rel_path`` (relative to repo root) belongs in the Colab ZIP."""
    posix = rel_path.as_posix()
    parts = set(rel_path.parts)
    name = rel_path.name

    if posix in KEEP_RELATIVE_PATHS:
        return True

    if parts & EXCLUDED_DIR_NAMES:
        return False

    # Exclude .env and .env.* except .env.example
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return False
    if posix.endswith(".streamlit/secrets.toml"):
        return False
    if posix == "build_info.json":
        # Written freshly inside the archive from live git state
        return False
    if name in {".DS_Store", "Thumbs.db", "Desktop.ini"}:
        return False

    if rel_path.suffix.lower() in EXCLUDED_EXTENSIONS:
        return False

    for prefix in EXCLUDED_PREFIXES:
        if posix.startswith(prefix):
            return False

    return True


def build_colab_zip(
    repo_root: str | Path,
    output_zip: str | Path,
) -> tuple[Path, list[str]]:
    """Package portable TrustRAG source files + ``build_info.json`` into ``output_zip``."""
    root = Path(repo_root).resolve()
    out_path = Path(output_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    build_info = build_provenance_info(root)
    included: list[str] = []
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(root)
            if not should_include(rel):
                continue
            arcname = f"TrustRAG/{rel.as_posix()}"
            zf.write(file_path, arcname=arcname)
            included.append(arcname)

        # Embed exact build provenance inside archive root
        zf.writestr(
            "TrustRAG/build_info.json",
            json.dumps(build_info, indent=2, sort_keys=True) + "\n",
        )
        included.append("TrustRAG/build_info.json")

    return out_path, included


def main() -> None:
    parser = argparse.ArgumentParser(description="Export portable TrustRAG ZIP for Colab.")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Path to TrustRAG repository root.",
    )
    parser.add_argument(
        "--output",
        default="D:/TrustRAG_exports/TrustRAG_colab_src.zip",
        help="Output ZIP file path (outside repo by default).",
    )
    args = parser.parse_args()
    out_path, included = build_colab_zip(args.repo_root, args.output)
    size_kb = out_path.stat().st_size / 1024.0
    info = build_provenance_info(Path(args.repo_root).resolve())
    print(
        f"Created {out_path} ({len(included)} files, {size_kb:.1f} KB) "
        f"| git={info['git_commit']} dirty={info['git_dirty']}"
    )


if __name__ == "__main__":
    main()
