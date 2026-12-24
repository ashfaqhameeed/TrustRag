"""CPU/RAM/GPU profiling, timing context manager, and sequential model helpers."""

from __future__ import annotations

import gc
import os
import platform
import time
from contextlib import contextmanager
from typing import Any, Iterator

import psutil


def get_cuda_memory_snapshot() -> dict[str, float | str | None]:
    """Return CUDA VRAM stats in MB when CUDA is available; safe no-op on CPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "gpu_name": None,
                "cuda_mem_allocated_mb": None,
                "cuda_mem_reserved_mb": None,
                "cuda_max_mem_allocated_mb": None,
            }
        return {
            "gpu_name": str(torch.cuda.get_device_name(0)),
            "cuda_mem_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
            "cuda_mem_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2),
            "cuda_max_mem_allocated_mb": round(
                torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2
            ),
        }
    except ImportError:
        return {
            "gpu_name": None,
            "cuda_mem_allocated_mb": None,
            "cuda_mem_reserved_mb": None,
            "cuda_max_mem_allocated_mb": None,
        }


def get_memory_snapshot() -> dict[str, Any]:
    """Return current process RSS (MB), system RAM stats, and optional CUDA VRAM stats."""
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    vm = psutil.virtual_memory()
    snapshot: dict[str, Any] = {
        "process_rss_mb": round(rss_mb, 2),
        "system_total_gb": round(vm.total / (1024**3), 2),
        "system_available_gb": round(vm.available / (1024**3), 2),
        "system_used_pct": round(float(vm.percent), 2),
    }
    snapshot.update(get_cuda_memory_snapshot())
    return snapshot


def get_hardware_summary() -> dict[str, Any]:
    """Collect lightweight local or cloud hardware metadata for run manifests."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "python_version": platform.python_version(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_total_gb": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = str(props.name)
            info["gpu_vram_total_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        info["torch_version"] = None
    return info


@contextmanager
def profile_stage(
    name: str,
    timings_ms: dict[str, float] | None = None,
) -> Iterator[dict[str, Any]]:
    """Measure wall-clock latency (ms), RAM, and optional GPU VRAM for a stage."""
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
        stats["gpu_name"] = mem_after["gpu_name"]
        stats["cuda_mem_allocated_mb"] = mem_after["cuda_mem_allocated_mb"]
        stats["cuda_max_mem_allocated_mb"] = mem_after["cuda_max_mem_allocated_mb"]
        if timings_ms is not None:
            timings_ms[name] = stats["elapsed_ms"]


def release_model_memory() -> None:
    """Trigger garbage collection and clear CUDA cache if CUDA is available."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
