import json
import sys

import pytest

from scripts import benchmark_evidence as bench
from vyaparslm.evaluation import timings


def test_expanded_parity_set_contains_exact_original_selection():
    rows = [
        {"id": str(i), "source_type": "synthetic", "language": ("en", "ta", "tanglish")[i % 3],
         "target": {"intent": "create_order", "missing": ["quantity"] if i == 30 else []}}
        for i in range(37)
    ]
    original = bench.stratified(rows[:11] + [rows[30]], None, bench.SEED)
    assert bench.parity_subset(rows, 12) == original
    expanded = bench.parity_subset(rows, 24)
    assert {bench.key(row) for row in expanded} == {bench.key(row) for row in rows[:23] + [rows[30]]}
    assert bench.parity_subset(rows, 24) == expanded
    with pytest.raises(ValueError, match="no clarification"):
        bench.parity_subset(rows[:24], 24)


def test_prepare_cli_defaults_and_switches(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "prepare", calls.append)
    argv = ["benchmark_evidence.py", "prepare", "--output", str(tmp_path), "--adapter", str(tmp_path),
            "--adapter-evaluation", str(tmp_path), "--data", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    assert calls[-1].prompts == 12
    assert calls[-1].frozen_data is None
    monkeypatch.setattr(sys, "argv", argv + ["--prompts", "24", "--frozen-data", str(tmp_path)])
    bench.main()
    assert calls[-1].prompts == 24
    assert calls[-1].frozen_data == tmp_path


def test_prepare_rejects_different_test_bytes_even_with_valid_staged_manifest(tmp_path):
    from argparse import Namespace

    original, staged = tmp_path / "frozen", tmp_path / "augmented"
    for root, value in ((original, "a"), (staged, "b")):
        root.mkdir()
        test_rows = root / "test.jsonl"
        test_rows.write_text(value, encoding="utf-8")
        manifest = {"splits": {"test": {"sha256": bench.sha(test_rows)}}}
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="original frozen split"):
        bench.prepare(Namespace(data=staged, frozen_data=original, prompts=24))


def test_timing_summary_uses_23_warm_samples_and_counts_cold_peak():
    warm = timings(list(range(1, 24)))
    measured = {"load_seconds": 1.1, "first_request": {"ttft_seconds": 4.0},
                "warm": {"ttft_seconds": warm, "total_seconds": warm, "tokens_per_second_after_first": warm}}
    predictions = [{"performance": {"working_set_bytes": value}} for value in [200, *range(1, 24)]]
    summary = bench.performance_summary(measured, predictions)
    assert summary["sampled_peak_working_set_bytes"] == 200
    assert summary["working_set_samples"] == 24
    assert summary["warm_request_seconds"]["n"] == 23
    assert summary["warm_request_seconds"]["median"] == 12
    assert summary["warm_request_seconds"]["p95"] == pytest.approx(21.9)


def test_quantization_deltas_use_f16_and_exclude_grammar():
    def measured(values):
        return {"slices": {"all": dict(zip(bench.QUALITY_METRICS, values, strict=True))}}

    results = {"F16": measured([1, 0.75, 0.75]), "Q8_0": measured([0.75, 0.75, 0.5]),
               "Q4_K_M-constrained": measured([1, 0.5, 0.5])}
    assert bench.quantization_deltas(results) == {
        "Q8_0": {"schema_validity": -25, "raw_intent_accuracy": 0, "intent_accuracy": -25}
    }
