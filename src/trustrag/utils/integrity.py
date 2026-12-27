"""Cross-platform artifact integrity hashing helpers (exact & canonical LF).

Policy:
- Always preserve original historical SHA-256 digests verbatim.
- For text research artifacts tracked across Windows/Linux/macOS, canonical LF
  normalization converts ONLY line endings (CRLF/CR -> LF) before hashing.
- Any substantive content change — including even a single character, digit,
  or trailing space — MUST fail integrity verification.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IntegrityResult:
    """Outcome of verifying one protected artifact against historical + canonical LF hashes."""

    path: str
    status: str  # "VERIFIED_EXACT" | "VERIFIED_CANONICAL_LF" | "FAILED" | "MISSING"
    match_mode: str  # "exact_bytes" | "canonical_lf_eol_only" | "mismatch" | "missing"
    expected_historical_sha256: str
    expected_canonical_lf_sha256: str
    actual_sha256: str | None
    actual_canonical_lf_sha256: str | None

    @property
    def ok(self) -> bool:
        return self.status in {"VERIFIED_EXACT", "VERIFIED_CANONICAL_LF"}


def normalize_eol_to_lf(raw: bytes) -> bytes:
    """Convert CRLF and lone CR line endings to LF without altering any other byte."""
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def compute_sha256_bytes(path: Path) -> str:
    """Compute raw byte SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_lf_sha256(path: Path) -> str:
    """Compute SHA-256 digest after strictly normalizing CRLF/CR line endings to LF."""
    raw = path.read_bytes()
    return hashlib.sha256(normalize_eol_to_lf(raw)).hexdigest()


def verify_protected_artifact(
    path: Path,
    *,
    rel_path: str,
    expected_historical_sha256: str,
    expected_canonical_lf_sha256: str,
) -> IntegrityResult:
    """Verify ``path`` against exact historical bytes or pure EOL-normalized canonical LF."""
    if not path.is_file():
        return IntegrityResult(
            path=rel_path,
            status="MISSING",
            match_mode="missing",
            expected_historical_sha256=expected_historical_sha256,
            expected_canonical_lf_sha256=expected_canonical_lf_sha256,
            actual_sha256=None,
            actual_canonical_lf_sha256=None,
        )

    actual_raw = compute_sha256_bytes(path)
    actual_lf = compute_canonical_lf_sha256(path)

    if actual_raw == expected_historical_sha256:
        return IntegrityResult(
            path=rel_path,
            status="VERIFIED_EXACT",
            match_mode="exact_bytes",
            expected_historical_sha256=expected_historical_sha256,
            expected_canonical_lf_sha256=expected_canonical_lf_sha256,
            actual_sha256=actual_raw,
            actual_canonical_lf_sha256=actual_lf,
        )

    if actual_lf == expected_canonical_lf_sha256:
        return IntegrityResult(
            path=rel_path,
            status="VERIFIED_CANONICAL_LF",
            match_mode="canonical_lf_eol_only",
            expected_historical_sha256=expected_historical_sha256,
            expected_canonical_lf_sha256=expected_canonical_lf_sha256,
            actual_sha256=actual_raw,
            actual_canonical_lf_sha256=actual_lf,
        )

    return IntegrityResult(
        path=rel_path,
        status="FAILED",
        match_mode="mismatch",
        expected_historical_sha256=expected_historical_sha256,
        expected_canonical_lf_sha256=expected_canonical_lf_sha256,
        actual_sha256=actual_raw,
        actual_canonical_lf_sha256=actual_lf,
    )


def load_integrity_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Load the 44-artifact historical + canonical LF integrity manifest."""
    import json

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return dict(data["artifacts"])
