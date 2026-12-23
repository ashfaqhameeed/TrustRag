"""CPU/RAM profiling, timing context manager, and sequential model helpers."""

from __future__ import annotations

import gc
import os
import platform
import time
from contextlib import contextmanager
from typing import Any, Iterator

import psutil


def get_memory_snapshot() -> dict[str, float]:
    """Return current process RSS (MB) and system virtual memory stats."""
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    vm = psutil.virtual_memory()
    return {
        "process_rss_mb": round(rss_mb, 2),
        "system_total_gb": round(vm.total / (1024**3), 2),
        "system_available_gb": round(vm.available / (1024**3), 2),
        "system_used_pct": round(float(vm.percent), 2),
    }


def get_hardware_summary() -> dict[str, Any]:
    """Collect lightweight local hardware metadata for run manifests."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "python_version": platform.python_version(),
        "cuda_available": False,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        info["torch_version"] = None
    return info


@contextmanager
def profile_stage(
    name: str,
    timings_ms: dict[str, float] | None = None,
) -> Iterator[dict[str, Any]]:
    """Measure wall-clock latency (ms) and memory snapshot for a pipeline stage."""
    mem_before = get_memory_snapshot()
    start = time.perf_counter()
    stats: dict[str, Any] = {
        "stage": name,
        "mem_before_rss_mb": mem_before["process_rss_mb"],
    }
    try:
        yield stats
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        mem_after = get_memory_snapshot()
        stats["elapsed_ms"] = round(elapsed_ms, 3)
        stats["mem_after_rss_mb"] = mem_after["process_rss_mb"]
        stats["peak_rss_mb"] = max(
            mem_before["process_rss_mb"], mem_after["process_rss_mb"]
        )
        stats["system_used_pct"] = mem_after["system_used_pct"]
        if timings_ms is not None:
            timings_ms[name] = stats["elapsed_ms"]


def release_model_memory() -> None:
    """Trigger garbage collection (and CUDA cache clear if ever present)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
