"""The 10 Pydantic test models. Their `model_json_schema()` output is what the engine compiles.

Grammar rules these models follow:
- every `str` has `max_length` (the grammar enforces it in code points);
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
    recursion ............ org_chart (list child), comment_thread (Optional child)
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


def Str(n: int):  # noqa: N802  (reads like a type in the field annotations)
    """A `str` limited to `n` code points."""
    return Annotated[str, Field(max_length=n)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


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
    tags: list[Str(20)]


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
    items: list[LineItem]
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
    ingredients: list[Ingredient]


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
    genres: list[Genre]
    review: Str(200) | None = None
    recommended: bool


# 9. Recursive through a list child: an empty list always closes it.
class OrgNode(_Strict):
    name: Str(40)
    role: Str(40)
    headcount: int
    reports: list[OrgNode]


# 10. Recursive through an Optional child: null always closes it.
class Comment(_Strict):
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
    """The JSON Schema (draft 2020-12) Pydantic generates for test model `name`."""
    return MODELS[name].model_json_schema()
