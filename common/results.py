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

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.env import REPO_ROOT, EnvInfo, collect_env

SCHEMA_VERSION = 1


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable hash of a config: sha256 over canonical JSON (sorted keys, no whitespace), first 16 hex."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def results_dir(project: str, default_root: str | Path | None = None) -> Path:
    """Directory to write results into.

    Uses the `RESULTS_DIR` env var when set (the Colab launcher points it at Drive), otherwise
    `<repo>/<project>/results/`. Creates the directory if needed.
    """
    env_dir = os.environ.get("RESULTS_DIR")
    path = Path(env_dir) if env_dir else Path(default_root or REPO_ROOT) / project / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


class ResultsWriter:
    """Writes records to one JSONL file and answers "has this config already been measured?"."""

    def __init__(self, path: str | Path, *, env: EnvInfo | None = None) -> None:
        """Open (or create) `path`. Collects the environment once if `env` is not given and loads
        existing config hashes so `exists` is O(1)."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.env = env or collect_env()
        _drop_partial_last_line(self.path)
        existing = load_records(self.path) if self.path.exists() else []
        self._hashes = {r["config_hash"] for r in existing}
        self._f = self.path.open("a", encoding="utf-8")

    def exists(self, config: Mapping[str, Any]) -> bool:
        """True if a record with this config's hash is already in the file."""
        return config_hash(config) in self._hashes

    def write(
        self,
        config: Mapping[str, Any],
        metrics: Mapping[str, Any],
        **extra: Any,
    ) -> dict[str, Any]:
        """Append one record (config + metrics + env + extra), flush and fsync, return the record."""
        record = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "config_hash": config_hash(config),
            "config": dict(config),
            "metrics": dict(metrics),
            "env": self.env.to_dict(),
            "extra": extra,
        }
        self._f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())
        self._hashes.add(record["config_hash"])
        return record

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> ResultsWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _drop_partial_last_line(path: Path) -> None:
    """Cut a half-written final line (dropped session) so new records start on a fresh line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Read all records from a JSONL file, skipping a truncated final line from an interrupted run."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    records = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break  # partial write from a dropped session
            raise
    return records


def iter_records(paths: list[str | Path]) -> Iterator[dict[str, Any]]:
    """Iterate records across several JSONL files (e.g. merged Drive downloads)."""
    for p in paths:
        yield from load_records(p)
