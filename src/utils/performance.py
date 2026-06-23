"""Runtime performance and memory logging helpers."""

from __future__ import annotations

import ctypes
import logging
import os
import time
from ctypes import wintypes


class ProcessMemoryCounters(ctypes.Structure):
    """Windows PROCESS_MEMORY_COUNTERS structure."""

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def current_rss_mb() -> float:
    """Return current process resident memory in MB on Windows."""
    if os.name != "nt":
        return 0.0

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()
    success = psapi.GetProcessMemoryInfo(
        process,
        ctypes.byref(counters),
        counters.cb,
    )
    if not success:
        return 0.0
    return counters.WorkingSetSize / (1024 * 1024)


def log_resource_usage(
    logger: logging.Logger,
    component: str,
    start_time: float,
    start_rss_mb: float,
) -> None:
    """Log elapsed time and RSS delta for a loading step."""
    elapsed = time.perf_counter() - start_time
    end_rss_mb = current_rss_mb()
    delta_rss_mb = end_rss_mb - start_rss_mb if end_rss_mb and start_rss_mb else 0.0
    logger.info(
        "%s loaded in %.3fs | RSS: %.2f MB | delta: %.2f MB",
        component,
        elapsed,
        end_rss_mb,
        delta_rss_mb,
    )
