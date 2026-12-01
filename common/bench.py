"""Timing helpers: warmup, CUDA synchronization, median and p90 over N runs.

Kernel-level work (#1) uses `triton.testing.do_bench` instead. This is for end-to-end and
operator-level timing everywhere else.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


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
        raise NotImplementedError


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
    raise NotImplementedError


def summarize(samples_ms: Sequence[float], *, warmup: int = 0) -> TimingStats:
    """Build `TimingStats` from raw samples. p90 uses linear interpolation (numpy's default)."""
    raise NotImplementedError


def set_seed(seed: int) -> None:
    """Seed `random`, numpy and torch (CPU + CUDA) for reproducible runs."""
    raise NotImplementedError
