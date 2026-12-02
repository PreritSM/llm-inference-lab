import json

import jsonschema
import pytest
from gcd.models import MODELS, schema_for
from gcd.validate import Outcome, strip_fence, validate_output
from pydantic import ValidationError

# One hand-written valid instance per test model, compact and in schema property order.
VALID = {
    "person": {"name": "Ada", "age": 36, "email": None, "is_member": True},
    "product": {"sku": "WB-01", "title": "Water bottle", "price": 19.5, "currency": "EUR",
                "in_stock": True, "tags": ["steel", "travel"]},
    "customer": {"name": "Bo", "shipping": {"street": "1 Main St", "city": "Dublin", "postal_code": "D01",
                 "country": "Ireland"}, "billing": None, "loyalty_points": 0},
    "order": {"order_id": "A1", "customer_name": "Cy", "items": [{"product": "Pen", "quantity": 2,
              "unit_price": 1.25}], "status": "shipped", "total": 2.5, "gift": False},
    "tool_call": {"tool": "calculator", "query": "17% of 2340", "max_results": None, "reason": "math",
                  "confident": True},
    "recipe": {"name": "Toast", "servings": 1, "prep_minutes": 3, "vegetarian": True,
               "ingredients": [{"name": "bread", "quantity": 1, "unit": "piece"}]},
    "weather": {"city": "Oslo", "temperature_c": -3.5, "humidity_pct": 80, "condition": "snow",
                "wind": {"speed_kmh": 12.0, "direction": "NW"}},
    "movie_review": {"title": "Bees", "year": 2021, "rating": 4.5, "genres": ["documentary"],
                     "review": None, "recommended": True},
    "org_chart": {"name": "Kim", "role": "CEO", "headcount": 3, "reports": [
        {"name": "Lee", "role": "CTO", "headcount": 1, "reports": [
            {"name": "Max", "role": "Engineer", "headcount": 0, "reports": []}]}]},
    "comment_thread": {"author": "a", "text": "First!", "upvotes": 2, "edited": False,
                       "reply": {"author": "b", "text": "No.", "upvotes": 0, "edited": True, "reply": None}},
}


def compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def deep(name: str, levels: int) -> dict:
    """A chain `levels` nodes deep of the recursive test model `name`."""
    if name == "org_chart":
        node = {"name": "n", "role": "r", "headcount": 1, "reports": []}
        for _ in range(levels - 1):
            node = {"name": "n", "role": "r", "headcount": 1, "reports": [node]}
    else:
        node = {"author": "a", "text": "t", "upvotes": 0, "edited": False, "reply": None}
        for _ in range(levels - 1):
            node = {"author": "a", "text": "t", "upvotes": 0, "edited": False, "reply": node}
    return node


def test_every_model_has_a_valid_example():
    assert set(VALID) == set(MODELS)


@pytest.mark.parametrize("name", list(MODELS))
def test_schema_is_valid_draft_2020_12(name):
    jsonschema.Draft202012Validator.check_schema(schema_for(name))


@pytest.mark.parametrize("name", list(MODELS))
def test_valid_examples_pass(name):
    v = validate_output(compact(VALID[name]), name, truncated=False)
    assert v.outcome is Outcome.VALID, v.error
    assert v.valid


def test_truncated_is_reported_separately_and_not_validated():
    text = compact(VALID["person"])  # even a valid-looking text counts as truncated
    v = validate_output(text, "person", truncated=True)
    assert v.outcome is Outcome.TRUNCATED and not v.valid


@pytest.mark.parametrize(
    "text",
    ['{"name":"Ada","age":36', "Sure! Here is the JSON: {}", "", '{"name":"Ada",}'],
)
def test_invalid_json(text):
    assert validate_output(text, "person", truncated=False).outcome is Outcome.INVALID_JSON


@pytest.mark.parametrize(
    ("name", "obj"),
    [
        ("person", {"name": "Ada", "age": "36", "email": None, "is_member": True}),  # str for int
        ("person", {"name": "Ada", "age": 36, "is_member": True, "nickname": "A"}),  # extra key
        ("person", {"name": "Ada", "email": None, "is_member": True}),  # missing required
        ("person", {"name": "x" * 41, "age": 1, "email": None, "is_member": False}),  # maxLength
        ("product", {**VALID["product"], "currency": "JPY"}),  # Literal
        ("order", {**VALID["order"], "status": "lost"}),  # Enum via $ref
        ("customer", {**VALID["customer"], "billing": {"street": "x"}}),  # anyOf [$ref, null]
        ("org_chart", {**VALID["org_chart"], "reports": [{"name": "Lee"}]}),  # recursive $ref
        ("movie_review", {**VALID["movie_review"], "genres": ["western"]}),  # list[Enum]
        ("product", {**VALID["product"], "tags": ["t"] * 9}),  # maxItems (DECISIONS 47)
        ("org_chart", deep("org_chart", 4)),  # depth cap: 4 levels > 3
        ("comment_thread", deep("comment_thread", 4)),  # depth cap: 4 levels > 3
    ],
)
def test_schema_errors(name, obj):
    v = validate_output(compact(obj), name, truncated=False)
    assert v.outcome is Outcome.SCHEMA_ERROR, v
    assert v.error


@pytest.mark.parametrize("name", ["org_chart", "comment_thread"])
def test_depth_cap_allows_exactly_max_depth(name):
    assert validate_output(compact(deep(name, 3)), name, truncated=False).valid
    with pytest.raises(ValidationError):  # Pydantic enforces the cap too, not only jsonschema
        MODELS[name].model_validate(deep(name, 4))


def test_list_bounds_allow_exactly_max_items():
    assert validate_output(compact({**VALID["product"], "tags": ["t"] * 8}), "product", truncated=False).valid
    with pytest.raises(ValidationError):
        MODELS["product"].model_validate({**VALID["product"], "tags": ["t"] * 9})


def test_unrolled_schema_has_one_def_per_level():
    defs = schema_for("comment_thread")["$defs"]
    assert list(defs) == ["Comment", "Comment_2", "Comment_3"]
    assert defs["Comment_3"]["properties"]["reply"] == {"type": "null", "default": None}
    leaf = schema_for("org_chart")["$defs"]["OrgNode_3"]["properties"]["reports"]
    assert leaf["maxItems"] == 0 and "items" not in leaf


def test_max_length_counts_code_points_not_bytes():
    # 40 non-ASCII code points = 80 UTF-8 bytes: still valid for Str(40).
    obj = {**VALID["person"], "name": "é" * 40}
    assert validate_output(compact(obj), "person", truncated=False).valid
    obj = {**VALID["person"], "name": "é" * 41}
    assert validate_output(compact(obj), "person", truncated=False).outcome is Outcome.SCHEMA_ERROR


def test_whitespace_is_allowed_by_the_validator():
    # The engine emits compact JSON, but validity is about the value, not the formatting.
    text = json.dumps(VALID["person"], indent=2)
    assert validate_output(text, "person", truncated=False).valid


def test_fenced_output_is_strict_invalid_but_lenient_valid():
    text = "```json\n" + compact(VALID["recipe"]) + "\n```"
    assert validate_output(text, "recipe", truncated=False).outcome is Outcome.INVALID_JSON
    assert validate_output(text, "recipe", truncated=False, lenient=True).valid


def test_strip_fence_leaves_unfenced_text_alone():
    assert strip_fence('  {"a":1}\n') == '{"a":1}'
    assert strip_fence('```\n{"a":1}\n```') == '{"a":1}'
    assert strip_fence('Here: ```json\n{"a":1}\n```') == 'Here: ```json\n{"a":1}\n```'
