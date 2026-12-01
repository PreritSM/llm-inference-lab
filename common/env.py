"""Capture the software/hardware environment that produced a measurement.

Every results record embeds an `EnvInfo` so any reported number can be traced to a GPU, driver,
library versions and git SHA. Heavy imports (torch, triton, vllm) happen lazily inside functions so
`common` imports cleanly in environments that lack them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Platform = Literal["laptop", "colab", "vast", "unknown"]


@dataclass(frozen=True)
class EnvInfo:
    """Snapshot of the environment. Missing components are recorded as None, never omitted."""

    gpu_name: str | None
    compute_capability: str | None  # e.g. "8.9"
    gpu_count: int
    driver_version: str | None
    cuda_runtime: str | None  # torch.version.cuda
    torch_version: str | None
    triton_version: str | None
    vllm_version: str | None
    python_version: str
    hostname: str
    platform: Platform
    git_sha: str | None
    git_dirty: bool | None

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of all fields."""
        raise NotImplementedError


def collect_env(repo_root: str | Path | None = None) -> EnvInfo:
    """Collect an `EnvInfo` for the current process.

    GPU fields come from torch.cuda (device 0) with nvidia-smi as fallback for the driver version.
    Library versions are None when the package is not importable.
    """
    raise NotImplementedError


def git_sha(repo_root: str | Path | None = None) -> tuple[str | None, bool | None]:
    """Return (full SHA of HEAD, dirty flag).

    Falls back to the `GIT_SHA` environment variable (set by the Colab launcher) when git is
    unavailable. A dirty tree is allowed locally but must never produce numbers that get reported.
    """
    raise NotImplementedError


def detect_platform() -> Platform:
    """Guess where we are running: Colab (google.colab importable), Vast (VAST_* env vars), or laptop."""
    raise NotImplementedError


def require_gpu(expected_substring: str) -> None:
    """Raise RuntimeError unless the GPU name contains `expected_substring` (case-insensitive).

    Scripts call this first so a wrong Colab GPU fails in seconds, not after a model download.
    """
    raise NotImplementedError
