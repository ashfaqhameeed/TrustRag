"""Unit tests for checkpointing/resumption, seeding, logging, and profiling."""

from __future__ import annotations

from pathlib import Path

import pytest

from trustrag.utils.checkpoint import JSONLCheckpointStore
from trustrag.utils.logging_utils import setup_logging
from trustrag.utils.profiling import get_hardware_summary, get_memory_snapshot, profile_stage
from trustrag.utils.seeding import set_global_seed


def test_checkpoint_append_resume_and_deduplication(tmp_path: Path) -> None:
    ckpt_file = tmp_path / "run.jsonl"
    store1 = JSONLCheckpointStore(ckpt_file, expected_config_hash="abc123")
    store1.write_meta({"seed": 42, "config_id": "C1_conventional_rag"})
    store1.append("C1_conventional_rag", "T001_complete", {"answer": "1980"})
    store1.append("C1_conventional_rag", "T001_complete", {"answer": "DUPLICATE"})
    store1.append("C1_conventional_rag", "T001_missing", {"answer": "none"})
    assert len(store1) == 2

    # Simulate abrupt trailing truncated JSON line
    with ckpt_file.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "broken_partial')

    store2 = JSONLCheckpointStore(ckpt_file, expected_config_hash="abc123")
    assert len(store2) == 2
    assert store2.has("C1_conventional_rag", "T001_complete")
    assert store2.has("C1_conventional_rag", "T001_missing")
    assert not store2.has("C1_conventional_rag", "T001_partial")


def test_checkpoint_rejects_mismatched_config_hash(tmp_path: Path) -> None:
    ckpt_file = tmp_path / "run.jsonl"
    store = JSONLCheckpointStore(ckpt_file, expected_config_hash="hash_v1")
    store.write_meta({"seed": 42})

    with pytest.raises(ValueError, match="config_hash mismatch"):
        JSONLCheckpointStore(ckpt_file, expected_config_hash="hash_v2")


def test_profiling_and_logging_smoke(tmp_path: Path) -> None:
    set_global_seed(42)
    timings: dict[str, float] = {}
    with profile_stage("noop", timings) as stats:
        _ = sum(range(1000))
    assert "noop" in timings
    assert timings["noop"] >= 0.0
    assert stats["peak_rss_mb"] > 0.0

    mem = get_memory_snapshot()
    assert mem["system_total_gb"] > 0.0

    hw = get_hardware_summary()
    assert "python_version" in hw
    try:
        import torch

        expected_cuda = bool(torch.cuda.is_available())
    except ImportError:
        expected_cuda = False
    assert hw["cuda_available"] is expected_cuda
    if expected_cuda:
        assert hw["gpu_name"] is not None
    else:
        assert hw["gpu_name"] is None

    log_file = tmp_path / "test.log"
    logger = setup_logging("INFO", log_file=log_file, json_format=True)
    logger.info("hello trustrag")
    assert log_file.is_file()
    assert "hello trustrag" in log_file.read_text(encoding="utf-8")
