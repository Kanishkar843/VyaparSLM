import json

import pytest

from vyaparslm.schema import build_target, canonical, parse


def test_complete_order_needs_confirmation():
    record = build_target("create_order", "en", {"product": "cake", "quantity": 2})
    assert parse(canonical(record)) == (True, record)
    record["action"]["requires_confirmation"] = False
    assert parse(canonical(record)) == (True, None)


def test_missing_slots_abstain():
    record = build_target("create_order", "ta", {"product": "கேக்"})
    assert record["action"] is None and record["missing"] == ["quantity"]
    assert parse(canonical(record)) == (True, record)
    record["missing"] = []
    assert parse(canonical(record)) == (True, None)


@pytest.mark.parametrize("name", ["execute_code", "cancel_order"])
def test_action_must_be_allowed_for_intent(name):
    record = build_target("create_order", "en", {"product": "cake", "quantity": 2})
    record["action"]["name"] = name
    assert parse(canonical(record)) == (True, None)


def test_rejects_coercion_unknown_enum_duplicate_and_fences():
    record = build_target("create_order", "en", {"product": "cake", "quantity": "2"})
    assert parse(json.dumps(record)) == (True, None)
    record["intent"] = "order"
    assert parse(json.dumps(record)) == (True, None)
    assert parse('{"a":0,"a":1}') == (False, None)
    assert parse('```json\n{}\n```') == (False, None)
    assert parse('{"x":NaN}') == (False, None)


def test_canonical_key_order():
    assert canonical({"b": 2, "a": 1}) == '{"a":1,"b":2}'
