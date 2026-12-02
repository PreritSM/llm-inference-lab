"""The 10 Pydantic test models. `schema_for(name)` is what the engine compiles, the prompt shows and the
validator checks: Pydantic's `model_json_schema()`, with recursion unrolled to the depth cap.

Grammar rules these models follow:
- every `str` has `max_length` (the grammar enforces it in code points);
- every list has `max_length` (`maxItems`), and recursive models have a depth cap (DECISIONS 47), so
  greedy repetition loops are cut off by the grammar instead of running to `max_new_tokens`;
- every Optional field defaults to None, and the grammar always emits it (as `null` when empty);
- extra keys are forbidden, so `jsonschema` and Pydantic agree on what "valid" means;
- no numeric bounds, patterns or formats: those keywords are out of scope.

Schema features covered, and where:
    $defs/$ref ........... customer, order, recipe, weather, movie_review, org_chart, comment_thread
    anyOf with null ...... person, customer ($ref | null), tool_call, weather ($ref | null), movie_review
    list[Model] .......... order, recipe, org_chart
    Literal / Enum ....... product, tool_call, recipe, weather (Literal); order, movie_review (Enum)
    int / float / bool ... every model has at least two of the three
    nested objects ....... customer, order, recipe, weather, org_chart, comment_thread
    maxItems ............. product, order, recipe, movie_review, org_chart
    recursion ............ org_chart (list child), comment_thread (Optional child); depth-capped
"""

from __future__ import annotations

import copy
from enum import StrEnum
from typing import Annotated, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def Str(n: int):  # noqa: N802  (reads like a type in the field annotations)
    """A `str` limited to `n` code points."""
    return Annotated[str, Field(max_length=n)]


def List(item, n: int):  # noqa: N802
    """A list of at most `n` items (`maxItems`)."""
    return Annotated[list[item], Field(max_length=n)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DepthCapped(_Strict):
    """A self-recursive model whose nesting depth (the top node is level 1) is at most MAX_DEPTH.

    Pydantic checks it here; `schema_for` unrolls the recursion to the same depth, so the grammar and
    `jsonschema` enforce it too.
    """

    MAX_DEPTH: ClassVar[int]
    CHILD: ClassVar[str]  # the recursive field: Optional[Self] or list[Self]

    def depth(self) -> int:
        child = getattr(self, self.CHILD)
        kids = child if isinstance(child, list) else [] if child is None else [child]
        return 1 + max((k.depth() for k in kids), default=0)

    @model_validator(mode="after")
    def _check_depth(self) -> Self:
        if (d := self.depth()) > self.MAX_DEPTH:
            raise ValueError(f"nesting depth {d} exceeds MAX_DEPTH={self.MAX_DEPTH}")
        return self


# 1. Flat object, one Optional string.
class Person(_Strict):
    name: Str(40)
    age: int
    email: Str(60) | None = None
    is_member: bool


# 2. Literal, float, list of scalars.
class Product(_Strict):
    sku: Str(16)
    title: Str(60)
    price: float
    currency: Literal["USD", "EUR", "GBP"]
    in_stock: bool
    tags: List(Str(20), 8)


# 3. Nested model via $ref, and an Optional $ref (anyOf [$ref, null]).
class Address(_Strict):
    street: Str(60)
    city: Str(40)
    postal_code: Str(12)
    country: Str(40)


class Customer(_Strict):
    name: Str(40)
    shipping: Address
    billing: Address | None = None
    loyalty_points: int


# 4. Enum class ($defs with "enum") and list[Model].
class OrderStatus(StrEnum):
    PENDING = "pending"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class LineItem(_Strict):
    product: Str(40)
    quantity: int
    unit_price: float


class Order(_Strict):
    order_id: Str(20)
    customer_name: Str(40)
    items: List(LineItem, 10)
    status: OrderStatus
    total: float
    gift: bool


# 5. Agent-style tool call: Literal selector, Optional int.
class ToolCall(_Strict):
    tool: Literal["web_search", "calculator", "get_weather", "send_email"]
    query: Str(120)
    max_results: int | None = None
    reason: Str(120)
    confident: bool


# 6. list[Model] whose items carry a Literal and a float.
class Ingredient(_Strict):
    name: Str(40)
    quantity: float
    unit: Literal["g", "kg", "ml", "l", "tsp", "tbsp", "cup", "piece"]


class Recipe(_Strict):
    name: Str(60)
    servings: int
    prep_minutes: int
    vegetarian: bool
    ingredients: List(Ingredient, 15)


# 7. Optional nested model.
class Wind(_Strict):
    speed_kmh: float
    direction: Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


class WeatherReport(_Strict):
    city: Str(40)
    temperature_c: float
    humidity_pct: int
    condition: Literal["sunny", "cloudy", "rain", "snow", "storm", "fog"]
    wind: Wind | None = None


# 8. list[Enum] and a long Optional string.
class Genre(StrEnum):
    ACTION = "action"
    COMEDY = "comedy"
    DRAMA = "drama"
    HORROR = "horror"
    SCIFI = "sci-fi"
    ANIMATION = "animation"
    DOCUMENTARY = "documentary"


class MovieReview(_Strict):
    title: Str(80)
    year: int
    rating: float
    genres: List(Genre, 4)
    review: Str(200) | None = None
    recommended: bool


# 9. Recursive through a list child: an empty list always closes it. The prompts ask for at most two
#    levels below the top, so 3 levels; at most 1 + 3 + 9 = 13 nodes.
class OrgNode(_DepthCapped):
    MAX_DEPTH: ClassVar[int] = 3
    CHILD: ClassVar[str] = "reports"

    name: Str(40)
    role: Str(40)
    headcount: int
    reports: List(OrgNode, 3)


# 10. Recursive through an Optional child: null always closes it. The prompts ask for at most three
#     comments deep.
class Comment(_DepthCapped):
    MAX_DEPTH: ClassVar[int] = 3
    CHILD: ClassVar[str] = "reply"

    author: Str(30)
    text: Str(140)
    upvotes: int
    edited: bool
    reply: Comment | None = None


# Order is part of the test set's identity: ids and the per-schema RNG streams follow it.
MODELS: dict[str, type[BaseModel]] = {
    "person": Person,
    "product": Product,
    "customer": Customer,
    "order": Order,
    "tool_call": ToolCall,
    "recipe": Recipe,
    "weather": WeatherReport,
    "movie_review": MovieReview,
    "org_chart": OrgNode,
    "comment_thread": Comment,
}


def schema_for(name: str) -> dict:
    """The JSON Schema (draft 2020-12) for test model `name`: Pydantic's, with recursion unrolled.

    A depth-capped model's single recursive $defs entry becomes MAX_DEPTH entries (`OrgNode`,
    `OrgNode_2`, `OrgNode_3`), each pointing at the next. At the last level the recursive field can
    only close: `reply` must be null, `reports` must be []. XGrammar has no depth setting, so this is
    how the grammar gets the cap.
    """
    model = MODELS[name]
    schema = model.model_json_schema()
    if issubclass(model, _DepthCapped):
        schema = _unroll(schema, model.__name__, model.MAX_DEPTH, model.CHILD)
    return schema


def unbounded_schema(name: str) -> dict:
    """Pydantic's schema without `maxItems` and without the unrolling: only for the frozen compiler's
    tests (`grammar.py` predates DECISIONS 47 and rejects keywords it doesn't know)."""
    return _drop_key(MODELS[name].model_json_schema(), "maxItems")


def _unroll(schema: dict, name: str, max_depth: int, child: str) -> dict:
    schema = copy.deepcopy(schema)
    body = schema["$defs"].pop(name)
    level = [name] + [f"{name}_{d}" for d in range(2, max_depth + 1)]
    for d, def_name in enumerate(level):
        node = copy.deepcopy(body)
        prop = node["properties"][child]
        last = d == len(level) - 1
        if "anyOf" in prop:  # Optional child: [$ref, null]
            if last:
                node["properties"][child] = {"type": "null", "default": None}
            else:
                prop["anyOf"] = [{"$ref": f"#/$defs/{level[d + 1]}"}, {"type": "null"}]
        else:  # list child
            if last:
                del prop["items"]
                prop["maxItems"] = 0
            else:
                prop["items"] = {"$ref": f"#/$defs/{level[d + 1]}"}
        schema["$defs"][def_name] = node
    return schema


def _drop_key(obj, key: str):
    if isinstance(obj, dict):
        return {k: _drop_key(v, key) for k, v in obj.items() if k != key}
    if isinstance(obj, list):
        return [_drop_key(v, key) for v in obj]
    return obj
