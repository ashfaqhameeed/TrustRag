"""Phase 11B regression tests: cross-platform LF/CRLF canonical hashing, tampering & hygiene."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from trustrag.utils.integrity import (
    compute_canonical_lf_sha256,
    load_integrity_manifest,
    verify_protected_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "experiments/manifests/protected_artifacts_integrity_manifest.json"


def test_canonical_lf_matches_both_lf_and_crlf_versions(tmp_path: Path) -> None:
    lf_bytes = b'{"key": "value"}\nline2\n'
    crlf_bytes = b'{"key": "value"}\r\nline2\r\n'
    lf_file = tmp_path / "artifact_lf.jsonl"
    crlf_file = tmp_path / "artifact_crlf.jsonl"
    lf_file.write_bytes(lf_bytes)
    crlf_file.write_bytes(crlf_bytes)

    hist_crlf_sha = hashlib.sha256(crlf_bytes).hexdigest()
    canon_lf_sha = hashlib.sha256(lf_bytes).hexdigest()

    # Exact historical bytes pass as VERIFIED_EXACT
    res_exact = verify_protected_artifact(
        crlf_file,
        rel_path="artifact.jsonl",
        expected_historical_sha256=hist_crlf_sha,
        expected_canonical_lf_sha256=canon_lf_sha,
    )
    assert res_exact.ok is True
    assert res_exact.status == "VERIFIED_EXACT"
    assert res_exact.match_mode == "exact_bytes"

    # Pure CRLF -> LF conversion passes as VERIFIED_CANONICAL_LF
    res_lf = verify_protected_artifact(
        lf_file,
        rel_path="artifact.jsonl",
        expected_historical_sha256=hist_crlf_sha,
        expected_canonical_lf_sha256=canon_lf_sha,
    )
    assert res_lf.ok is True
    assert res_lf.status == "VERIFIED_CANONICAL_LF"
    assert res_lf.match_mode == "canonical_lf_eol_only"
    assert compute_canonical_lf_sha256(lf_file) == compute_canonical_lf_sha256(crlf_file)


def test_genuine_content_modifications_fail_integrity_verification(tmp_path: Path) -> None:
    orig = b'{"score": 0.85, "status": "ANSWER"}\n'
    canon_lf_sha = hashlib.sha256(orig).hexdigest()

    cases = {
        "one_char_change": b'{"score": 0.86, "status": "ANSWER"}\n',
        "trailing_space": b'{"score": 0.85, "status": "ANSWER"} \n',
        "extra_blank_line": b'{"score": 0.85, "status": "ANSWER"}\n\n',
        "flipped_status": b'{"score": 0.85, "status": "REFUSE"}\n',
    }
    for name, modified in cases.items():
        p = tmp_path / f"{name}.jsonl"
        p.write_bytes(modified)
        res = verify_protected_artifact(
            p,
            rel_path=f"{name}.jsonl",
            expected_historical_sha256=canon_lf_sha,
            expected_canonical_lf_sha256=canon_lf_sha,
        )
        assert res.ok is False, f"Tampered case unexpectedly passed: {name}"
        assert res.status == "FAILED"
        assert res.match_mode == "mismatch"


def test_missing_file_fails_integrity_verification(tmp_path: Path) -> None:
    res = verify_protected_artifact(
        tmp_path / "does_not_exist.jsonl",
        rel_path="does_not_exist.jsonl",
        expected_historical_sha256="0" * 64,
        expected_canonical_lf_sha256="0" * 64,
    )
    assert res.ok is False
    assert res.status == "MISSING"


def test_integrity_manifest_preserves_all_44_historical_hashes() -> None:
    from test_phase6a_prep import PROTECTED_HASHES

    manifest = load_integrity_manifest(MANIFEST_PATH)
    assert len(manifest) == 44
    for rel, expected_hist in PROTECTED_HASHES.items():
        assert rel in manifest
        assert manifest[rel]["historical_original_sha256"] == expected_hist
        assert manifest[rel]["zero_substantive_diff_worktree_vs_head"] is True


def test_gitattributes_protects_artifact_directories() -> None:
    ga = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for pattern in (
        "experiments/artifacts/** -text",
        "experiments/configs/** -text",
        "data/benchmarks/** -text",
        "configs/frozen_policy_phase5e.yaml -text",
    ):
        assert pattern in ga, f"Missing .gitattributes rule: {pattern}"


def test_licenses_present() -> None:
    lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    data_lic = (REPO_ROOT / "LICENSE-DATA.md").read_text(encoding="utf-8")
    assert "MIT License" in lic
    assert "Hameed Ashfaq" in lic
    assert "CC BY 4.0" in data_lic


def test_no_personal_username_in_tracked_text_files() -> None:
    needle = "users" + "\\" + "md" + "abd"
    needle_posix = "users" + "/" + "md" + "abd"
    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"], text=True
    ).splitlines() if (REPO_ROOT / ".git").exists() else []
    for rel in tracked:
        p = REPO_ROOT / rel
        if not p.exists() or p.suffix.lower() in {".png", ".pdf", ".jpg", ".zip"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        assert needle not in txt and needle_posix not in txt, (
            f"Personal filesystem path found in {rel}"
        )
