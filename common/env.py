"""Capture the software/hardware environment that produced a measurement.

Every results record embeds an `EnvInfo` so any reported number can be traced to a GPU, driver,
library versions and git SHA. Heavy imports (torch, triton, vllm) happen lazily inside functions so
`common` imports cleanly in environments that lack them.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform as _platform
import shutil
import socket
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Platform = Literal["laptop", "colab", "vast", "unknown"]

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    # Colab hosts vary, so host CPU, RAM and disk are recorded too.
    cpu_model: str | None = None
    cpu_count: int | None = None
    host_ram_gb: float | None = None
    disk_free_gb: float | None = None

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of all fields."""
        return asdict(self)


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run(cmd: list[str], cwd: str | Path | None = None) -> str | None:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _proc_field(path: str, key: str) -> str | None:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(key):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def collect_env(repo_root: str | Path | None = None) -> EnvInfo:
    """Collect an `EnvInfo` for the current process.

    GPU fields come from torch.cuda (device 0) with nvidia-smi as fallback for the driver version.
    Library versions are None when the package is not importable.
    """
    gpu_name = cc = cuda_rt = None
    gpu_count = 0
    try:
        import torch

        cuda_rt = torch.version.cuda
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            cc = "{}.{}".format(*torch.cuda.get_device_capability(0))
    except ImportError:
        pass
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    mem_kb = _proc_field("/proc/meminfo", "MemTotal")
    sha, dirty = git_sha(repo_root)
    return EnvInfo(
        gpu_name=gpu_name,
        compute_capability=cc,
        gpu_count=gpu_count,
        driver_version=driver.splitlines()[0] if driver else None,
        cuda_runtime=cuda_rt,
        torch_version=_version("torch"),
        triton_version=_version("triton"),
        vllm_version=_version("vllm"),
        python_version=_platform.python_version(),
        hostname=socket.gethostname(),
        platform=detect_platform(),
        git_sha=sha,
        git_dirty=dirty,
        cpu_model=_proc_field("/proc/cpuinfo", "model name") or _platform.processor() or None,
        cpu_count=os.cpu_count(),
        host_ram_gb=round(int(mem_kb.split()[0]) / 1024**2, 1) if mem_kb else None,
        disk_free_gb=round(shutil.disk_usage(Path(repo_root or REPO_ROOT)).free / 1024**3, 1),
    )


def git_sha(repo_root: str | Path | None = None) -> tuple[str | None, bool | None]:
    """Return (full SHA of HEAD, dirty flag).

    Falls back to the `GIT_SHA` environment variable (set by the Colab launcher) when git is
    unavailable. A dirty tree is allowed locally but must never produce numbers that get reported.
    """
    root = Path(repo_root or REPO_ROOT)
    sha = _run(["git", "rev-parse", "HEAD"], cwd=root)
    if sha is None:
        return os.environ.get("GIT_SHA"), None
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root)
    return sha, (bool(status) if status is not None else None)


def detect_platform() -> Platform:
    """Guess where we are running: Colab (google.colab importable), Vast (VAST_* env vars), or laptop."""
    try:
        import google.colab  # noqa: F401

        return "colab"
    except ImportError:
        pass
    if any(k.startswith("VAST_") for k in os.environ):
        return "vast"
    return "laptop" if _platform.system() == "Linux" else "unknown"


def require_gpu(expected_substring: str) -> None:
    """Raise RuntimeError unless the GPU name contains `expected_substring` (case-insensitive).

    Scripts call this first so a wrong Colab GPU fails in seconds, not after a model download.
    """
    name = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) or ""
    if expected_substring.lower() not in name.lower():
        raise RuntimeError(f"Wrong GPU: expected {expected_substring!r}, got {name or 'none'!r}")
