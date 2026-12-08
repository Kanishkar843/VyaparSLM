import pytest

from vyaparslm import data


def test_unicode_normalization_preserves_tamil_marks():
    assert data.normalized("  CAFÉ!  விலை? ") == "café விலை"
    assert data.normalized("Cafe\u0301") == "café"


def test_translation_and_template_conflicts():
    common = {"parent_id": "group", "annotated": "send to [city : X] tomorrow"}
    rows = [
        {**common, "split": "train", "text": "who will send this for me"},
        {**common, "split": "test", "text": "who will collect this for me"},
    ]
    assert {key[0] for key, splits in data.conflicts(rows).items() if len(splits) > 1} == {
        "group", "template", "one_word",
    }


def test_authored_families_are_split_disjoint():
    rows = list(data.read_supplement())
    assert {row["language"] for row in rows} == {"en", "ta", "tanglish"}
    assert all(len(split) == 1 for split in data.conflicts(rows).values())


def test_reader_and_split_reproducibility(tmp_path):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = tmp_path / "source"
    folder.mkdir()
    metadata = {"info": {"features": {key: {"names": [label]} for key, label in (
        ("intent", "weather_query"), ("scenario", "weather"),
    )}}}
    for locale in data.LANGUAGES:
        for index, split in enumerate(data.SPLITS):
            row = {
                "id": str(index), "locale": locale, "partition": "dev" if index == 1 else split,
                "scenario": 0, "intent": 0, "utt": f"{locale} forecast for week {index}",
                "annot_utt": f"forecast for week {index}",
            }
            table = pa.Table.from_pylist([row]).replace_schema_metadata({
                "huggingface": json.dumps(metadata),
            })
            pq.write_table(table, folder / f"{locale}-{split}.parquet")
    first = data.prepare(folder, tmp_path / "a", 2)
    second = data.prepare(folder, tmp_path / "b", 2)
    assert first == second and not first["cross_split_fingerprints"]
    for split in data.SPLITS:
        assert (tmp_path / "a" / f"{split}.jsonl").read_bytes() == (
            tmp_path / "b" / f"{split}.jsonl").read_bytes()
    bad_file = folder / "ta-IN-train.parquet"
    table = pq.read_table(bad_file).set_column(1, "locale", pa.array(["en-US"]))
    pq.write_table(table, bad_file)
    with pytest.raises(ValueError, match="official partition or locale"):
        list(data.read_massive(folder))
