"""Shared helpers for every portfolio project: environment capture, JSONL results, timing.

Installed in editable mode (`pip install -e /content/repo` in Colab).
"""

from common.bench import TimingStats, now_ms, set_seed, summarize, sync, time_cuda
from common.env import EnvInfo, collect_env, git_sha, require_gpu
from common.results import ResultsWriter, config_hash, load_records, results_dir

__all__ = [
    "EnvInfo",
    "ResultsWriter",
    "TimingStats",
    "collect_env",
    "config_hash",
    "git_sha",
    "load_records",
    "now_ms",
    "require_gpu",
    "results_dir",
    "set_seed",
    "summarize",
    "sync",
    "time_cuda",
]
