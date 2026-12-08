"""Rescore saved held-out predictions and compare paired synthetic perturbations."""

import argparse
import json
import re
from pathlib import Path

from .data import read_split, sha
from .evaluation import sliced, structured

_JSON_FENCE = re.compile(r"\A[ \t]*\x60{3}json[ \t]*\r?\n(?P<body>.*?)\r?\n[ \t]*\x60{3}[ \t]*\Z", re.DOTALL)


def strip_json_fence(raw):
    """Remove one complete outer Markdown JSON fence if it wraps an object."""
    match = _JSON_FENCE.fullmatch(raw.strip())
    if match and not re.search(r"^[ \t]*\x60{3}", match["body"], re.MULTILINE):
        body = match["body"].strip()
        if body.startswith("{") and body.endswith("}"):
            return body
    return raw


def prediction_key(record):
    return record["id"], record["language"]


def align(rows, predictions):
    indexed = {}
    for record in predictions:
        key = prediction_key(record)
        if key in indexed:
            raise ValueError(f"duplicate prediction key {key!r}")
        if not isinstance(record["raw"], str):
            raise ValueError(f"prediction {key!r} must be text")
        indexed[key] = record["raw"]
    expected = [prediction_key(row) for row in rows]
    expected_keys = set(expected)
    if len(expected_keys) != len(expected):
        raise ValueError("dataset keys must be unique")
    missing = len(expected_keys - indexed.keys())
    unexpected = len(indexed.keys() - expected_keys)
    if missing or unexpected:
        raise ValueError(f"prediction coverage mismatch: {missing} missing, {unexpected} unexpected")
    return [indexed[key] for key in expected]


def score_protocols(rows, outputs):
    normalized = [strip_json_fence(raw) for raw in outputs]
    return {
        "strict_raw": sliced(rows, outputs, structured),
        "fence_stripped": sliced(rows, normalized, structured),
        "fences_removed": sum(a != b for a, b in zip(outputs, normalized, strict=True)),
    }


def metric_deltas(original, perturbed):
    deltas = {}
    for protocol in ("strict_raw", "fence_stripped"):
        deltas[protocol] = groups = {}
        for name, metrics in original[protocol].items():
            after = perturbed[protocol][name]
            groups[name] = {
                "n": metrics["n"],
                "perturbed_minus_original": {
                    key: (after[key] - value if value is not None and after[key] is not None else None)
                    for key, value in metrics.items() if key != "n" and (value is None or isinstance(value, (int, float)))
                },
            }
    return deltas


def read_run(directory, digest, robustness):
    summary = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if (summary["evaluation"] != "test" or summary["synthetic_robustness"] is not robustness
            or summary["data_manifest_sha256"] != digest):
        raise ValueError("evaluation metadata disagrees with the test manifest or requested evaluation mode")
    with (directory / "predictions.jsonl").open(encoding="utf-8") as stream:
        predictions = [json.loads(line) for line in stream]
    return summary, predictions


def run(data, original_dir, perturbed_dir=None):
    manifest_path = data / "manifest.json"
    digest = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen = manifest["splits"]["test"]
    if sha(data / "test.jsonl") != frozen["sha256"]:
        raise ValueError("test split digest disagrees with the frozen manifest")
    rows = read_split(data, "test")
    if len(rows) != frozen["rows"]:
        raise ValueError("test split row count disagrees with the frozen manifest")
    original, predictions = read_run(original_dir, digest, False)
    outputs = align(rows, predictions)
    report = {
        "data_manifest_sha256": digest,
        "model": original["model"],
        "adapter": original["adapter"],
        "generation": original["generation"],
        "fence_policy": "Unwrap one complete outer Markdown json fence around an object. Score the result with the same JSON parser and schema.",
        "test": score_protocols(rows, outputs),
    }
    if perturbed_dir is not None:
        perturbed, predictions = read_run(perturbed_dir, digest, True)
        if any(original[key] != perturbed[key] for key in ("model", "adapter", "generation", "seed")):
            raise ValueError("paired runs must use the same model, adapter, decoding settings, and seed")
        synthetic_pairs = [(row, raw) for row, raw in zip(rows, outputs, strict=True)
                           if row["source_type"] == "synthetic"]
        if not synthetic_pairs:
            raise ValueError("paired robustness requires synthetic rows in the test split")
        synthetic, raw_original = zip(*synthetic_pairs, strict=True)
        original_scores = score_protocols(synthetic, raw_original)
        perturbed_scores = score_protocols(synthetic, align(synthetic, predictions))
        report["robustness"] = {
            "scope": "Held-out synthetic rows, paired by id and language.",
            "perturbation": "Replace trailing sentence punctuation and add one ASCII casing and deletion typo outside string entity spans where possible.",
            "batch_grouping_may_differ": original["generation"]["evaluation_batch_size"] > 1,
            "original": original_scores,
            "perturbed": perturbed_scores,
            "deltas": metric_deltas(original_scores, perturbed_scores),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True, help="completed standard held-out evaluation directory")
    parser.add_argument("--perturbed", type=Path, help="completed synthetic robustness evaluation directory")
    parser.add_argument("--output", type=Path, required=True, help="new aggregate JSON report")
    args = parser.parse_args()
    report = run(args.data, args.original, args.perturbed)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
