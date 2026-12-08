import json

import pytest

from vyaparslm.data import sha
from vyaparslm.diagnostics import align, run, strip_json_fence
from vyaparslm.schema import build_target, canonical


def test_only_unwrap_complete_outer_json_fence():
    fenced = "\x60\x60\x60json\r\n{}\r\n\x60\x60\x60"
    assert strip_json_fence(fenced) == "{}"
    for untouched in (
        "{}",
        "answer " + fenced,
        fenced + "\nanswer",
        fenced + "\n" + fenced,
        "\x60\x60\x60json\n\x60\x60\x60json\n{}\n\x60\x60\x60\n\x60\x60\x60",
    ):
        assert strip_json_fence(untouched) == untouched


def test_align_uses_language_and_rejects_incomplete_or_duplicate_rows():
    rows = [{"id": "same", "language": language} for language in ("ta", "en")]
    records = [{**row, "raw": row["language"]} for row in reversed(rows)]
    assert align(rows, records) == ["ta", "en"]
    with pytest.raises(ValueError, match="coverage mismatch"):
        align(rows, records[:1])
    with pytest.raises(ValueError, match="duplicate prediction key"):
        align(rows, [*records, records[0]])


def test_report_scores_fences_and_pairs_only_synthetic_rows(tmp_path):
    rows = [
        {"id": "101", "language": language, "source_type": source, "target": build_target("greeting", language, {})}
        for language, source in (("ta", "massive"), ("en", "synthetic"), ("tanglish", "synthetic"))
    ]
    data = tmp_path / "data"
    data.mkdir()
    test_path = data / "test.jsonl"
    test_path.write_text("\n".join(map(canonical, rows)), encoding="utf-8")
    manifest = {"splits": {"test": {"rows": len(rows), "sha256": sha(test_path)}}}
    (data / "manifest.json").write_text(canonical(manifest), encoding="utf-8")

    def saved_run(name, examples, robustness, adapter="checkpoint-000040"):
        path = tmp_path / name
        path.mkdir()
        summary = {
            "evaluation": "test", "seed": 843, "synthetic_robustness": robustness,
            "data_manifest_sha256": sha(data / "manifest.json"), "model": {"revision": "test"},
            "adapter": adapter, "generation": {"evaluation_batch_size": 4},
        }
        (path / "evaluation.json").write_text(canonical(summary), encoding="utf-8")
        predictions = [{"id": row["id"], "language": row["language"], "raw": raw} for row, raw in examples]
        (path / "predictions.jsonl").write_text("\n".join(map(canonical, predictions)), encoding="utf-8")
        return path

    outputs = list(zip(rows, map(lambda r: canonical(r["target"]), rows), strict=True))
    original = saved_run("original", reversed(outputs), False)
    noisy_rows = [(row, raw if row["language"] == "en" else "\x60\x60\x60json\n" + raw + "\n\x60\x60\x60")
                  for row, raw in outputs[1:]]
    perturbed = saved_run("perturbed", reversed(noisy_rows), True)
    report = run(data, original, perturbed)
    assert report["test"]["strict_raw"]["all"]["n"] == 3
    paired = report["robustness"]
    assert paired["original"]["strict_raw"]["all"]["n"] == 2
    assert paired["perturbed"]["fences_removed"] == 1
    assert paired["deltas"]["strict_raw"]["all"]["perturbed_minus_original"]["schema_validity"] == -0.5
    assert paired["deltas"]["fence_stripped"]["language/tanglish"]["perturbed_minus_original"]["schema_validity"] == 0
    encoded = json.dumps(report)
    assert '"raw":' not in encoded
    mismatched = saved_run("mismatched", noisy_rows, True, adapter="checkpoint-000050")
    with pytest.raises(ValueError, match="paired runs must use the same model"):
        run(data, original, mismatched)

    test_path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="test split digest"):
        run(data, original)
