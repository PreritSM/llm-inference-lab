"""CPU tests for the shared helpers (no torch needed)."""

import json

import pytest

from common.bench import summarize
from common.env import EnvInfo
from common.results import ResultsWriter, config_hash, load_records

ENV = EnvInfo(
    gpu_name=None, compute_capability=None, gpu_count=0, driver_version=None, cuda_runtime=None,
    torch_version=None, triton_version=None, vllm_version=None, python_version="3.12", hostname="h",
    platform="laptop", git_sha="0" * 40, git_dirty=False,
)


def test_summarize_median_and_interpolated_p90():
    s = summarize([float(x) for x in range(1, 11)])
    assert s.median_ms == 5.5
    assert s.p90_ms == pytest.approx(9.1)  # numpy.percentile([1..10], 90)
    assert (s.min_ms, s.max_ms, s.n) == (1.0, 10.0, 10)
    assert summarize([3.0]).p90_ms == 3.0
    with pytest.raises(ValueError):
        summarize([])


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_writer_resumes_and_survives_a_partial_last_line(tmp_path):
    path = tmp_path / "r.jsonl"
    with ResultsWriter(path, env=ENV) as w:
        w.write({"k": 1}, {"m": 1.0}, note="x")
    with path.open("a") as f:
        f.write('{"schema_version": 1, "conf')  # session dropped mid-write
    assert len(load_records(path)) == 1
    with ResultsWriter(path, env=ENV) as w:
        assert w.exists({"k": 1}) and not w.exists({"k": 2})
        w.write({"k": 2}, {"m": 2.0})
    recs = load_records(path)
    assert [r["config"]["k"] for r in recs] == [1, 2]
    assert recs[0]["extra"] == {"note": "x"} and recs[0]["env"]["git_sha"] == "0" * 40
    assert all(json.loads(line) for line in path.read_text().splitlines())
