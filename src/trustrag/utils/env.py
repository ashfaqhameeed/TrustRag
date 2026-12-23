"""Pre-import runtime environment and D-drive cache enforcement utilities.

Call :func:`bootstrap_cache_env` at the top of CLI and experiment entrypoints
*before* importing ``torch``, ``transformers``, ``sentence_transformers``, or
``huggingface_hub`` so cache directories actually apply at runtime rather than
being merely documented in ``.env.example``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

DEFAULT_CACHE_ROOT = Path("D:/TrustRAG_cache")

DEFAULT_CACHE_VARS: dict[str, Path] = {
    "HF_HOME": DEFAULT_CACHE_ROOT / "huggingface",
    "OLLAMA_MODELS": DEFAULT_CACHE_ROOT / "ollama_models",
    "PIP_CACHE_DIR": DEFAULT_CACHE_ROOT / "pip",
    "TMP": DEFAULT_CACHE_ROOT / "tmp",
    "TEMP": DEFAULT_CACHE_ROOT / "tmp",
}


def bootstrap_cache_env(
    *,
    env_file: str | Path | None = None,
    cache_overrides: Mapping[str, str | Path] | None = None,
    override_existing: bool = False,
    create_dirs: bool = True,
) -> dict[str, str]:
    """Load optional ``.env`` and ensure cache environment variables are set.

    Parameters
    ----------
    env_file:
        Optional path to a ``.env`` file. Loaded via ``python-dotenv`` without
        overriding already-exported process variables unless ``override_existing``.
    cache_overrides:
        Optional explicit mapping (e.g., from YAML config ``cache:`` section).
    override_existing:
        If ``True``, overwrite existing process environment variables with
        values from ``cache_overrides`` / ``DEFAULT_CACHE_VARS``.
    create_dirs:
        Create resolved cache directories if they do not exist yet.

    Returns
    -------
    dict[str, str]
        The resolved values for all managed cache environment variables.
    """
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=override_existing)

    resolved: dict[str, str] = {}
    targets: dict[str, str] = {
        key: str(val) for key, val in DEFAULT_CACHE_VARS.items()
    }
    if cache_overrides:
        for key, val in cache_overrides.items():
            if val is not None and str(val).strip():
                targets[key] = str(val)

    for key, default_value in targets.items():
        current = os.environ.get(key)
        if override_existing or not current:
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
    return {key: os.environ.get(key, "") for key in DEFAULT_CACHE_VARS}


def assert_caches_under_root(expected_root: str | Path = DEFAULT_CACHE_ROOT) -> None:
    """Verify all managed cache variables resolve beneath ``expected_root``."""
    root = Path(expected_root).resolve()
    bad: list[str] = []
    for key in DEFAULT_CACHE_VARS:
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
