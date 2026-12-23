"""Atomic JSONL checkpointing and resumption for long-running experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def make_checkpoint_key(config_id: str, example_id: str) -> str:
    """Build deterministic unique key for a single evaluation record."""
    return f"{config_id}::{example_id}"


class JSONLCheckpointStore:
    """Append-safe, resumable JSONL checkpoint store.

    Each line stores a JSON object containing ``key``, ``config_id``,
    ``example_id``, and ``payload``. Writes flush and fsync to minimize
    corruption risk on abrupt interruption.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        expected_config_hash: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.meta_path = self.checkpoint_path.with_suffix(
            self.checkpoint_path.suffix + ".meta.json"
        )
        self.expected_config_hash = expected_config_hash
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self._completed: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if self.meta_path.is_file() and self.expected_config_hash is not None:
            with self.meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            stored_hash = meta.get("config_hash")
            if stored_hash and stored_hash != self.expected_config_hash:
                raise ValueError(
                    "Checkpoint config_hash mismatch: "
                    f"stored={stored_hash!r}, current={self.expected_config_hash!r}"
                )

        if not self.checkpoint_path.is_file():
            return

        with self.checkpoint_path.open("r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()

        for idx, raw_line in enumerate(lines):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Skip a trailing truncated line left by an interrupted write
                if idx == len(lines) - 1:
                    continue
                raise
            key = record.get("key")
            if key:
                self._completed[str(key)] = record

    def write_meta(self, meta: dict[str, Any]) -> None:
        """Atomically persist checkpoint metadata (config hash, seed, commit)."""
        payload = dict(meta)
        if self.expected_config_hash is not None:
            payload.setdefault("config_hash", self.expected_config_hash)
        tmp_path = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.meta_path)

    def has(self, config_id: str, example_id: str) -> bool:
        return make_checkpoint_key(config_id, example_id) in self._completed

    def append(
        self,
        config_id: str,
        example_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Append one completed record atomically (skip duplicate key writes)."""
        key = make_checkpoint_key(config_id, example_id)
        if key in self._completed:
            return
        record = {
            "key": key,
            "config_id": config_id,
            "example_id": example_id,
            "payload": payload,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self._completed[key] = record

    def records(self) -> list[dict[str, Any]]:
        return list(self._completed.values())

    def completed_keys(self) -> set[str]:
        return set(self._completed.keys())

    def __len__(self) -> int:
        return len(self._completed)
