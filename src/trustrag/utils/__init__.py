"""Shared utilities: runtime cache env, logging, seeding, profiling, checkpointing."""

from trustrag.utils.checkpoint import JSONLCheckpointStore, make_checkpoint_key
from trustrag.utils.env import (
    assert_caches_under_root,
    bootstrap_cache_env,
    get_resolved_cache_env,
)
from trustrag.utils.logging_utils import setup_logging
from trustrag.utils.profiling import (
    get_hardware_summary,
    get_memory_snapshot,
    profile_stage,
    release_model_memory,
)
from trustrag.utils.seeding import set_global_seed

__all__ = [
    "JSONLCheckpointStore",
    "assert_caches_under_root",
    "bootstrap_cache_env",
    "get_hardware_summary",
    "get_memory_snapshot",
    "get_resolved_cache_env",
    "make_checkpoint_key",
    "profile_stage",
    "release_model_memory",
    "set_global_seed",
    "setup_logging",
]
