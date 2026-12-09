from collections import Counter

import pytest

from vyaparslm.augmentation import stage, validate_synthetic
from vyaparslm.data import sha
from vyaparslm.schema import build_target, canonical


def row(id_, text, split, *, intent="greeting", entities=None):
    return {
        "id": id_, "parent_id": f"family:{id_}", "text": text, "split": split,
        "language": "en", "source_type": "synthetic",
        "target": build_target(intent, "en", entities or {}),
    }


def test_staging_preserves_original_bytes_and_records_provenance(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    originals = {
        "train": row("train", "Hello, shopkeeper.", "train"),
        "validation": row("validation", "Good morning, team.", "validation"),
        "test": row("test", "Welcome and how are you?", "test"),
    }
    splits = {}
    for split, item in originals.items():
        path = original / f"{split}.jsonl"
        path.write_bytes((canonical(item) + "\r\n").encode())
        splits[split] = {"sha256": sha(path), "rows": 1}
    (original / "manifest.json").write_text(canonical({"splits": splits}), encoding="utf-8")

    added = row("new", "Could I purchase 3 red notebooks?", "train", intent="create_order",
                entities={"quantity": 3, "product": "red notebooks"})
    authored = tmp_path / "synthetic.jsonl"
    authored.write_text(canonical(added) + "\n", encoding="utf-8")
    output = tmp_path / "augmented"
    manifest = stage(original, authored, output)
    prefix = (original / "train.jsonl").read_bytes()
    assert (output / "train.jsonl").read_bytes() == prefix + (canonical(added) + "\n").encode()
    for split in ("validation", "test"):
        filename = f"{split}.jsonl"
        assert (output / filename).read_bytes() == (original / filename).read_bytes()
        assert manifest["splits"][split] == splits[split]
    assert manifest["splits"]["train"]["by_intent_language"] == Counter({"greeting/en": 1, "create_order/en": 1})
    assert manifest["augmentation"]["synthetic_sha256"] == sha(authored)
    with pytest.raises(FileExistsError):
        stage(original, authored, output)


def test_staging_rejects_holdout_near_match_without_examining_labels():
    original = {"train": [], "validation": [], "test": [row("heldout", "greetings to you all this morning", "test")]}
    example = row("new", "greetings to you all this evening", "train")
    with pytest.raises(ValueError, match="one_word fingerprints"):
        validate_synthetic([example], original)


@pytest.mark.parametrize("entities", [{"product": "RED notebooks"}, {"quantity": 2}])
def test_staging_rejects_non_surface_entities(entities):
    example = row("new", "Could I purchase 12 red notebooks?", "train",
                  intent="create_order", entities=entities)
    with pytest.raises(ValueError, match="without an exact surface form"):
        validate_synthetic([example], {"train": [], "validation": [], "test": []})
