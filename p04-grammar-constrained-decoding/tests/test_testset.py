import json
from collections import Counter

import pytest
from gcd.models import MODELS, schema_for
from gcd.testset import DEFAULT_PATH, PROMPTS, build_testset, dumps, file_sha256, load_testset


@pytest.fixture(scope="module")
def rows():
    return build_testset()


def test_size_10_schemas_x_20_prompts(rows):
    assert len(rows) == 200
    assert Counter(r["schema_name"] for r in rows) == {name: 20 for name in MODELS}


def test_ids_unique_and_prompts_unique_per_schema(rows):
    assert len({r["id"] for r in rows}) == 200
    by_schema = Counter((r["schema_name"], r["messages"][1]["content"]) for r in rows)
    assert max(by_schema.values()) == 1


def test_prompt_contains_the_exact_compact_schema(rows):
    for r in rows:
        system, user = r["messages"]
        assert system["role"] == "system" and user["role"] == "user"
        assert system["content"].endswith(json.dumps(schema_for(r["schema_name"]), separators=(",", ":")))


def test_same_system_prompt_within_a_schema(rows):
    systems = {}
    for r in rows:
        systems.setdefault(r["schema_name"], set()).add(r["messages"][0]["content"])
    assert all(len(s) == 1 for s in systems.values())


def test_deterministic_for_a_seed_and_different_across_seeds():
    assert dumps(build_testset(seed=0)) == dumps(build_testset(seed=0))
    assert dumps(build_testset(seed=0)) != dumps(build_testset(seed=1))


def test_every_schema_has_prompt_material():
    assert set(PROMPTS) == set(MODELS)


def test_too_many_prompts_raises():
    with pytest.raises(ValueError):
        build_testset(per_schema=10_000)


def test_committed_file_is_up_to_date(rows):
    # The file on disk is what every run reads (and hashes). Regenerate with scripts/make_testset.py.
    assert DEFAULT_PATH.exists(), "run scripts/make_testset.py"
    assert DEFAULT_PATH.read_text(encoding="utf-8") == dumps(rows)
    assert load_testset() == rows
    assert len(file_sha256()) == 64
