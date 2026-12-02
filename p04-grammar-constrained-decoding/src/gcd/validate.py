"""Schema validity check: valid = json.loads + jsonschema.validate + Pydantic model_validate_json.

Outputs that hit `max_new_tokens` are their own outcome (`TRUNCATED`) and are never validated: they
count as invalid but are reported separately, like `finish_reason="length"`.

`lenient=True` first strips surrounding whitespace and one Markdown code fence. It exists only to
describe the unconstrained baseline fairly ("x% strict, y% if you strip the fence"); the headline
schema-valid rate is always the strict one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from functools import cache

import jsonschema
from pydantic import BaseModel, ValidationError

from gcd.models import MODELS, schema_for

_FENCE = re.compile(r"\A```[A-Za-z]*\n?(.*?)\n?```\Z", re.DOTALL)


class Outcome(StrEnum):
    VALID = "valid"
    TRUNCATED = "truncated"  # hit max_new_tokens; not validated
    INVALID_JSON = "invalid_json"  # json.loads failed
    SCHEMA_ERROR = "schema_error"  # parsed, but jsonschema rejected it
    PYDANTIC_ERROR = "pydantic_error"  # jsonschema accepted it, Pydantic did not


@dataclass(frozen=True)
class Validation:
    outcome: Outcome
    error: str | None = None  # first line of the failing check's message

    @property
    def valid(self) -> bool:
        return self.outcome is Outcome.VALID


@cache
def _validator(name: str) -> jsonschema.protocols.Validator:
    schema = schema_for(name)  # the unrolled, depth-capped schema the grammar enforces
    cls = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
    cls.check_schema(schema)
    return cls(schema)


def strip_fence(text: str) -> str:
    """Remove surrounding whitespace and one ```/```json fence, if the whole text is fenced."""
    text = text.strip()
    m = _FENCE.match(text)
    return m.group(1).strip() if m else text


def validate_output(text: str, schema_name: str, *, truncated: bool, lenient: bool = False) -> Validation:
    """Classify one generated output for test model `schema_name`."""
    if truncated:
        return Validation(Outcome.TRUNCATED)
    if lenient:
        text = strip_fence(text)
    model: type[BaseModel] = MODELS[schema_name]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return Validation(Outcome.INVALID_JSON, str(e))
    err = jsonschema.exceptions.best_match(_validator(schema_name).iter_errors(obj))
    if err is not None:
        return Validation(Outcome.SCHEMA_ERROR, err.message.splitlines()[0])
    try:
        model.model_validate_json(text)
    except ValidationError as e:
        return Validation(Outcome.PYDANTIC_ERROR, str(e).splitlines()[0])
    return Validation(Outcome.VALID)
