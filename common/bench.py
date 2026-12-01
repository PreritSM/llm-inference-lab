"""Timing helpers: warmup, CUDA synchronization, median and p90 over N runs.

Kernel-level work (#1) uses `triton.testing.do_bench` instead. This is for end-to-end and
operator-level timing everywhere else.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TimingStats:
    """Summary of repeated timings, in milliseconds."""

    median_ms: float
    p90_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    n: int
    warmup: int

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict for `ResultsWriter.write(metrics=...)`."""
        return asdict(self)


def _torch_cuda():
    """Return `torch.cuda` when torch is importable and a GPU is present, else None."""
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda if torch.cuda.is_available() else None


def sync() -> None:
    """`torch.cuda.synchronize()` when a GPU is present; no-op otherwise (CPU tests)."""
    cuda = _torch_cuda()
    if cuda is not None:
        cuda.synchronize()


def now_ms() -> float:
    """Synchronize CUDA, then return a monotonic wall-clock time in ms.

    Bracket a region with two calls to time it end to end, including queued GPU work.
    """
    sync()
    return time.perf_counter_ns() / 1e6


def time_cuda(
    fn: Callable[[], object],
    *,
    warmup: int = 10,
    iters: int = 100,
    sync: bool = True,
    use_cuda_events: bool = True,
) -> TimingStats:
    """Time `fn` after `warmup` untimed calls.

    Each iteration is bracketed by `torch.cuda.synchronize()` (when `sync`) so asynchronous kernel
    launches are fully counted. With `use_cuda_events`, per-iteration time comes from CUDA events;
    otherwise from `time.perf_counter_ns`.
    """
    cuda = _torch_cuda()

    def do_sync() -> None:
        if sync and cuda is not None:
            cuda.synchronize()

    for _ in range(warmup):
        fn()
    do_sync()
    samples: list[float] = []
    for _ in range(iters):
        if use_cuda_events and cuda is not None:
            start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            do_sync()
            t0 = time.perf_counter_ns()
            fn()
            do_sync()
            samples.append((time.perf_counter_ns() - t0) / 1e6)
    return summarize(samples, warmup=warmup)


def summarize(samples_ms: Sequence[float], *, warmup: int = 0) -> TimingStats:
    """Build `TimingStats` from raw samples. p90 uses linear interpolation (numpy's default)."""
    if not samples_ms:
        raise ValueError("summarize() needs at least one sample")
    xs = sorted(float(x) for x in samples_ms)
    pos = 0.9 * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return TimingStats(
        median_ms=statistics.median(xs),
        p90_ms=xs[lo] + (xs[hi] - xs[lo]) * (pos - lo),
        mean_ms=statistics.fmean(xs),
        min_ms=xs[0],
        max_ms=xs[-1],
        n=len(xs),
        warmup=warmup,
    )


def set_seed(seed: int) -> None:
    """Seed `random`, numpy and torch (CPU + CUDA) for reproducible runs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)  # also seeds every CUDA device
    except ImportError:
        pass
