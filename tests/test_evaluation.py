from vyaparslm.evaluation import sliced, stratified, structured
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
