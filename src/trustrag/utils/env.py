"""Pre-import runtime environment and portable cache enforcement utilities.

Works seamlessly across:
- Local Windows (``D:\\TrustRAG_cache\\*``)
- Google Colab Linux (Google Drive mount when available, else ``/content/TrustRAG_cache``)
- Generic Linux / macOS (``~/.cache/trustrag``)

Call :func:`bootstrap_cache_env` at the top of CLI, notebook, and experiment
entrypoints *before* importing ``torch``, ``transformers``,
``sentence_transformers``, or ``huggingface_hub``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath
from typing import Mapping

from dotenv import load_dotenv

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def is_windows_drive_path(path_str: str) -> bool:
    """Return True if ``path_str`` looks like a Windows drive-letter path (e.g. ``D:/...``)."""
    return bool(_WINDOWS_DRIVE_RE.match(str(path_str).strip()))


def is_colab_environment() -> bool:
    """Return True when running inside a Google Colab runtime."""
    return bool(
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or (os.name != "nt" and os.path.isdir("/content") and os.path.exists("/content/sample_data"))
    )


def get_default_cache_root() -> Path:
    """Return platform-appropriate default cache root directory."""
    override = os.environ.get("TRUSTRAG_CACHE_ROOT", "").strip()
    if override and (os.name == "nt" or not is_windows_drive_path(override)):
        return Path(override)

    if os.name == "nt":
        return Path("D:/TrustRAG_cache")

    if is_colab_environment():
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.is_dir():
            return drive_root / "TrustRAG_cache"
        return Path("/content/TrustRAG_cache")

    return Path.home() / ".cache" / "trustrag"


def get_default_cache_vars(cache_root: str | Path | None = None) -> dict[str, Path]:
    """Build managed cache env var mapping beneath ``cache_root``."""
    root = Path(cache_root) if cache_root is not None else get_default_cache_root()
    return {
        "HF_HOME": root / "huggingface",
        "OLLAMA_MODELS": root / "ollama_models",
        "PIP_CACHE_DIR": root / "pip",
        "TMP": root / "tmp",
        "TEMP": root / "tmp",
    }


DEFAULT_CACHE_ROOT = Path("D:/TrustRAG_cache") if os.name == "nt" else get_default_cache_root()
DEFAULT_CACHE_VARS = get_default_cache_vars(DEFAULT_CACHE_ROOT)


def resolve_portable_path(path_str: str | Path, *, fallback_under_cache: str | None = None) -> str:
    """Remap Windows drive paths cleanly when executing on non-Windows hosts."""
    raw = str(path_str).strip()
    if os.name != "nt" and is_windows_drive_path(raw):
        default_root = get_default_cache_root()
        posix_root = PurePosixPath(default_root.as_posix())
        if fallback_under_cache:
            return str(posix_root / fallback_under_cache)
        leaf = raw.replace("\\", "/").rstrip("/").split("/")[-1]
        return str(posix_root / leaf) if leaf else str(posix_root)
    return str(Path(raw))


def bootstrap_cache_env(
    *,
    env_file: str | Path | None = None,
    cache_overrides: Mapping[str, str | Path] | None = None,
    override_existing: bool = False,
    create_dirs: bool = True,
) -> dict[str, str]:
    """Load optional ``.env`` and ensure cache environment variables are set.

    On non-Windows hosts (e.g., Google Colab), Windows drive-letter paths from
    shared configs/templates are automatically remapped beneath
    :func:`get_default_cache_root` instead of creating literal ``D:`` folders.
    """
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=override_existing)

    default_vars = get_default_cache_vars()
    targets: dict[str, str] = {key: str(val) for key, val in default_vars.items()}
    if cache_overrides:
        for key, val in cache_overrides.items():
            if val is not None and str(val).strip():
                leaf = default_vars[key].name if key in default_vars else None
                targets[key] = resolve_portable_path(val, fallback_under_cache=leaf)

    resolved: dict[str, str] = {}
    for key, default_value in targets.items():
        current = os.environ.get(key)
        invalid_on_host = bool(
            current and os.name != "nt" and is_windows_drive_path(current)
        )
        if override_existing or not current or invalid_on_host:
            path_str = str(Path(default_value))
            os.environ[key] = path_str
            resolved[key] = path_str
        else:
            resolved[key] = current

    if create_dirs:
        for path_str in set(resolved.values()):
            Path(path_str).mkdir(parents=True, exist_ok=True)

    return resolved


def get_resolved_cache_env() -> dict[str, str]:
    """Return currently active values of the managed cache environment variables."""
    return {key: os.environ.get(key, "") for key in get_default_cache_vars()}


def assert_caches_under_root(expected_root: str | Path | None = None) -> None:
    """Verify all managed cache variables resolve beneath ``expected_root``."""
    root = (
        Path(expected_root).resolve()
        if expected_root is not None
        else get_default_cache_root().resolve()
    )
    bad: list[str] = []
    for key in get_default_cache_vars():
        val = os.environ.get(key, "")
        if not val:
            bad.append(f"{key} is unset")
            continue
        try:
            Path(val).resolve().relative_to(root)
        except ValueError:
            bad.append(f"{key}={val!r} is outside {str(root)!r}")
    if bad:
        raise RuntimeError("Cache directory enforcement failed: " + "; ".join(bad))
