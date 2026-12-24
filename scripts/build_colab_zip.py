"""Build a portable TrustRAG source-code ZIP for uploading to Google Colab.

Strictly excludes credentials, ``.env`` files, ``.git``, virtual environments,
caches, temporary files, bulky raw/processed/index data, and model weights.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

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
    """Package portable TrustRAG source files into ``output_zip``."""
    root = Path(repo_root).resolve()
    out_path = Path(output_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
    print(f"Created {out_path} ({len(included)} files, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
