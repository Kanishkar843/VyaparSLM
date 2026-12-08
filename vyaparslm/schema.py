"""Validate model proposals. This module has no business-action executor."""

import json
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field as Bound, StringConstraints, model_validator


class Intent(StrEnum):
    CREATE = "create_order"
    CANCEL = "cancel_order"
    STATUS = "order_status"
    PRICE = "price_enquiry"
    STOCK = "availability_enquiry"
    DELIVERY = "delivery_enquiry"
    GREETING = "greeting"
    THANKS = "thanks"
    OUT_OF_DOMAIN = "out_of_domain"
    UNSUPPORTED = "unsupported_action"


REQUIRED = {
    Intent.CREATE: ("product", "quantity"),
    Intent.CANCEL: ("order_id",),
    Intent.STATUS: ("order_id",),
    Intent.PRICE: ("product",),
    Intent.STOCK: ("product",),
    Intent.DELIVERY: ("destination",),
}
SIDE_EFFECTS = {Intent.CREATE, Intent.CANCEL}
Language = Literal["en", "ta", "tanglish", "mixed", "unknown"]
Field = Literal["product", "quantity", "order_id", "destination"]
EntityText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Entities(StrictModel):
    product: EntityText | None = None
    quantity: Annotated[int, Bound(ge=1, le=10000)] | None = None
    order_id: EntityText | None = None
    destination: EntityText | None = None


class Action(StrictModel):
    name: Literal[
        "create_order", "cancel_order", "order_status",
        "price_enquiry", "availability_enquiry", "delivery_enquiry",
    ]
    requires_confirmation: bool


class Proposal(StrictModel):
    v: Literal["1"]
    intent: Intent
    language: Language
    entities: Entities
    action: Action | None
    missing: list[Field]

    @model_validator(mode="after")
    def enforce_routing(self):
        if self.entities.model_fields_set - set(REQUIRED.get(self.intent, ())):
            raise ValueError("unexpected entity field for intent")
        expected = build_target(self.intent, self.language, self.entities.model_dump(exclude_none=True))
        if self.model_dump(mode="json", exclude_none=True) != {
            key: value for key, value in expected.items() if value is not None
        }:
            raise ValueError("entities, required fields, action, or confirmation conflict with intent")
        return self


def build_target(intent, language, entities):
    intent = Intent(intent)
    required = REQUIRED.get(intent, ())
    if set(entities) - set(required):
        raise ValueError(f"unexpected entity for {intent}")
    missing = sorted(set(required) - entities.keys())
    action = None
    if required and not missing:
        action = {"name": intent.value, "requires_confirmation": intent in SIDE_EFFECTS}
    return {
        "v": "1", "intent": intent.value, "language": language, "entities": entities,
        "action": action, "missing": missing,
    }


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key")
    return fields


def _no_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def decode(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_no_constant)


def parse(raw):
    """Return (valid JSON, validated output or None)."""
    try:
        decoded = decode(raw)
    except (ValueError, RecursionError):
        return False, None
    if not isinstance(decoded, dict):
        return True, None
    try:
        proposal = Proposal.model_validate_json(canonical(decoded))
    except (ValueError, RecursionError):
        return True, None
    normalized = proposal.model_dump(mode="json")
    normalized["entities"] = proposal.entities.model_dump(exclude_none=True)
    return True, normalized
