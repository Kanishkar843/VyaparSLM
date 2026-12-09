"""Tests for locked holdout and offline entity/error scoring."""

import json

import pytest

from vyaparslm import independent
from vyaparslm.data import sha
from vyaparslm.schema import build_target, canonical


def write_data(directory, rows, split="test"):
    directory.mkdir()
    path = directory / f"{split}.jsonl"
    path.write_bytes("".join(canonical(row) + "\n" for row in rows).encode())
    manifest = {"splits": {split: {"sha256": sha(path), "rows": len(rows)}}}
    (directory / "manifest.json").write_text(canonical(manifest), encoding="utf-8")


def test_holdout_counts_and_checkout_line_endings(monkeypatch, tmp_path):
    corpus = tmp_path / "independent.json"
    authored = independent.CORPUS.read_text(encoding="utf-8")
    corpus.write_text(authored, encoding="utf-8", newline="\r\n")
    monkeypatch.setattr(independent, "CORPUS", corpus)
    rows = independent.authored_rows()
    assert len(rows) == 54
    assert len({row["parent_id"] for row in rows}) == 54
    assert all(sum(row["language"] == lang for row in rows) == 18 for lang in independent.LANGUAGES)
    corpus.write_text(authored + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="locked benchmark"):
        independent.authored_rows()


def test_independent_text_rejects_training_overlap(tmp_path):
    holdout = independent.authored_rows()
    old = {**holdout[0], "id": "some-training-id", "parent_id": "different-family", "split": "train"}
    write_data(tmp_path / "existing", [old], "train")
    with pytest.raises(ValueError, match="overlaps the train"):
        independent.check_overlap(holdout, tmp_path / "existing", ("train",), require_frozen=False)


def test_entity_exact_micro_macro_and_error_counts():
    gold_order = build_target("create_order", "en", {"product": "clamps", "quantity": 7})
    gold_price = build_target("price_enquiry", "en", {"product": "gasket"})
    gold_ood = build_target("out_of_domain", "en", {})
    guess_order = build_target("create_order", "en", {"product": "clamps", "quantity": 8})
    guess_stock = build_target("availability_enquiry", "en", {"product": "boom"})
    metrics = independent.detailed_metrics(
        [{"target": target} for target in (gold_order, gold_price, gold_ood)],
        [canonical(guess_order), "invalid JSON", canonical(guess_stock)],
    )
    assert metrics["entity_micro_f1"] == pytest.approx(1 / 3)
    assert metrics["entity_macro_f1"] == pytest.approx(1 / 4)
    assert metrics["entity_fields"]["quantity"] == {"tp": 0, "fp": 1, "fn": 1, "gold_support": 1, "f1": 0}
    assert metrics["rows_with_errors"] == 3
    assert metrics["error_categories"]["incorrect_entity_value"] == 1
    assert metrics["error_categories"]["invalid_json"] == 1
    assert metrics["error_categories"]["unsupported_route"] == 1


def test_score_keeps_strict_and_fence_protocols_separate(tmp_path):
    row = independent.authored_rows()[0]
    test_data = tmp_path / "data"
    write_data(test_data, [row])
    directory = tmp_path / "predictions"
    directory.mkdir()
    manifest_digest = sha(test_data / "manifest.json")
    meta = {"evaluation": "test", "data_manifest_sha256": manifest_digest}
    (directory / "evaluation.json").write_text(json.dumps(meta), encoding="utf-8")
    raw = "\x60\x60\x60json\n" + canonical(row["target"]) + "\n\x60\x60\x60"
    record = {"id": row["id"], "language": row["language"], "raw": raw}
    (directory / "predictions.jsonl").write_text(canonical(record) + "\n", encoding="utf-8")
    result = independent.score(test_data, directory)
    assert result["strict_raw"]["all"]["schema_validity"] == 0
    assert result["fence_stripped"]["all"]["schema_validity"] == 1
    assert result["fences_removed"] == 1
    assert result["row_errors"] == [{"id": row["id"], "language": row["language"],
                                     "categories": ("invalid_json",)}]
    meta["data_manifest_sha256"] = "wrong"
    (directory / "evaluation.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction metadata"):
        independent.score(test_data, directory)
