"""Append-only JSONL results with environment stamping and skip-if-exists resumption.

Record schema (one JSON object per line):
    {
      "schema_version": 1,
      "timestamp": "<UTC ISO-8601>",
      "config_hash": "<16 hex chars>",
      "config": {...},     # every knob that affects the measurement
      "metrics": {...},    # the measured numbers
      "env": {...},        # common.env.EnvInfo.to_dict()
      "extra": {...}       # optional free-form fields
    }

Each record is written and flushed (fsync) as soon as it is measured, so a dropped Colab session loses
at most the measurement in progress. The hash covers `config` only; results directories are
separated per commit (see `results_dir`), so re-running a commit resumes and a new commit re-measures.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from common.env import EnvInfo

SCHEMA_VERSION = 1


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable hash of a config: sha256 over canonical JSON (sorted keys, no whitespace), first 16 hex."""
    raise NotImplementedError


def results_dir(project: str, default_root: str | Path | None = None) -> Path:
    """Directory to write results into.

    Uses the `RESULTS_DIR` env var when set (the Colab launcher points it at Drive), otherwise
    `<repo>/<project>/results/`. Creates the directory if needed.
    """
    raise NotImplementedError


class ResultsWriter:
    """Writes records to one JSONL file and answers "has this config already been measured?"."""

    def __init__(self, path: str | Path, *, env: EnvInfo | None = None) -> None:
        """Open (or create) `path`. Collects the environment once if `env` is not given and loads
        existing config hashes so `exists` is O(1)."""
        raise NotImplementedError

    def exists(self, config: Mapping[str, Any]) -> bool:
        """True if a record with this config's hash is already in the file."""
        raise NotImplementedError

    def write(
        self,
        config: Mapping[str, Any],
        metrics: Mapping[str, Any],
        **extra: Any,
    ) -> dict[str, Any]:
        """Append one record (config + metrics + env + extra), flush and fsync, return the record."""
        raise NotImplementedError

    def __enter__(self) -> ResultsWriter:
        raise NotImplementedError

    def __exit__(self, *exc: object) -> None:
        raise NotImplementedError


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Read all records from a JSONL file, skipping a truncated final line from an interrupted run."""
    raise NotImplementedError


def iter_records(paths: list[str | Path]) -> Iterator[dict[str, Any]]:
    """Iterate records across several JSONL files (e.g. merged Drive downloads)."""
    raise NotImplementedError
