from vyaparslm.evaluation import noisy_synthetic, sliced, stratified, structured
from vyaparslm.schema import build_target, canonical


def test_structured_metrics_include_invalid_as_failures():
    gold = build_target("create_order", "en", {"product": "tea", "quantity": 2})
    clarification = build_target("cancel_order", "en", {})
    rows = [{"target": gold}, {"target": clarification}]
    values = structured(rows, [canonical(gold), "broken"])
    assert values["schema_validity"] == values["intent_accuracy"] == 0.5
    assert values["entity_f1"] == 1
    assert values["clarification_f1"] == 0
    assert values["unsafe_routes"] == 0


def test_output_slices_and_limit():
    rows = [
        {"id": str(i), "language": language, "source_type": "synthetic",
         "target": build_target("greeting", language, {})}
        for i, language in enumerate(("ta", "en", "tanglish", "ta", "en"))
    ]
    sampled = stratified(rows, 3, 843)
    assert {row["language"] for row in sampled} == {"ta", "en", "tanglish"}
    assert sampled == stratified(list(reversed(rows)), 3, 843)
    result = sliced(rows, [canonical(row["target"]) for row in rows], structured)
    assert result["language/ta"]["n"] == 2
    assert result["source_language/synthetic/en"]["schema_validity"] == 1


def test_scores_raw_intent_and_invalid_enums_separately():
    gold = build_target("greeting", "en", {})
    rows = [{"target": gold}, {"target": gold}]
    bad_language = {**gold, "language": "fr"}
    bad_action = {**gold, "action": {"name": ["bogus"], "requires_confirmation": True}}
    result = structured(rows, [canonical(bad_language), canonical(bad_action)])
    assert result["invalid_enum_rate"] == 1
    assert result["raw_intent_accuracy"] == 1
    assert result["schema_validity"] == 0


def test_noise_keeps_entity_strings_and_original_targets():
    gold = build_target("price_enquiry", "en", {"product": "cotton towels"})
    row = {"id": "test", "target": gold, "text": "cotton towels pricing?", "source_type": "synthetic"}
    noisy = noisy_synthetic([row, {**row, "source_type": "massive"}])
    assert len(noisy) == 1
    assert noisy[0]["text"] == "cotton towels PRIing !!!"
    assert noisy[0]["target"] == gold and row["text"] == "cotton towels pricing?"
