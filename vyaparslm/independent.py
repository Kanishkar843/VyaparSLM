"""Stage the locked independent holdout and score saved predictions offline."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from .data import SEED, SPLITS, normalized, read_split, sha, signatures
from .diagnostics import align, strip_json_fence
from .evaluation import sliced, structured
from .schema import Intent, SIDE_EFFECTS, build_target, canonical, parse

CORPUS = Path(__file__).with_name("independent.json")
CORPUS_SHA = "acb1807a6faa087e3a912075323ab24da12366dee734d2aa5f6182c4edd3ab0a"
FROZEN_SHA = "2f4b1603511c94d4ee9f5cb89a3a11a5a6eacc225c89f8412ef9becf21150043"
LANGUAGES = {"en", "ta", "tanglish"}
PER_LANGUAGE = 18


def authored_rows():
    source = CORPUS.read_text(encoding="utf-8")
    # Normalize checkout line endings before verifying the authoring digest.
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != CORPUS_SHA:
        raise ValueError("the independent corpus differs from the locked benchmark")
    rows = []
    ids, texts = set(), set()
    for row in json.loads(source):
        text = row["text"]
        key = normalized(text)
        identifier = f"independent:{row['id']}"
        if not key or key in texts or identifier in ids:
            raise ValueError("the independent corpus contains a blank or duplicate example")
        ids.add(identifier)
        texts.add(key)
        target = build_target(row["intent"], row["language"], row["entities"])
        if parse(canonical(target))[1] != target:
            raise ValueError(f"invalid authored proposal for {identifier}")
        rows.append({
            "id": identifier, "parent_id": identifier, "language": row["language"],
            "text": text, "target": target, "split": "test", "source_type": "synthetic",
        })
    expected = {language: PER_LANGUAGE for language in LANGUAGES}
    if Counter(row["language"] for row in rows) != expected:
        raise ValueError("the independent corpus has unbalanced language coverage")
    for language in LANGUAGES:
        if {row["target"]["intent"] for row in rows if row["language"] == language} != set(Intent):
            raise ValueError(f"missing intent coverage for {language}")
    return rows


def verified_split(directory, split, frozen):
    path = directory / f"{split}.jsonl"
    if sha(path) != frozen["sha256"]:
        raise ValueError(f"{split} hash differs from its manifest")
    rows = read_split(directory, split)
    if len(rows) != frozen["rows"]:
        raise ValueError(f"{split} row count differs from its manifest")
    return rows


def check_overlap(rows, directory, splits, require_frozen):
    path = directory / "manifest.json"
    digest = sha(path)
    if require_frozen and digest != FROZEN_SHA:
        raise ValueError("the original frozen manifest has changed")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for split in splits:
        other = verified_split(directory, split, manifest["splits"][split])
        keys = {key for row in other for key in signatures(row)}
        for row in rows:
            if any(key in keys for key in signatures(row)):
                raise ValueError(f"independent example {row['id']} overlaps the {split} split")
    return digest


def prepare(frozen_data, output, against_train=()):
    if output.exists():
        raise FileExistsError(f"choose a fresh evaluation output directory, {output}")
    rows = authored_rows()
    source_digest = check_overlap(rows, frozen_data, SPLITS, require_frozen=True)
    extra_train_digests = [
        check_overlap(rows, directory, ("train",), require_frozen=False)
        for directory in against_train
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="independent-") as directory:
        staged = Path(directory)
        test = staged / "test.jsonl"
        test.write_bytes("".join(canonical(row) + "\n" for row in rows).encode("utf-8"))
        coverage = Counter(row["language"] for row in rows)
        counts = Counter(row["target"]["intent"] for row in rows)
        manifest = {
            "benchmark": "vyaparslm-independent-v1", "seed": SEED,
            "provenance": "Independently authored synthetic scenarios; reserved for evaluation",
            "corpus_sha256": CORPUS_SHA, "original_manifest_sha256": source_digest,
            "additional_train_manifests_sha256": extra_train_digests,
            "overlap_checks": ["id group", "normalized exact text", "one-word signature"],
            "splits": {"test": {"rows": len(rows), "sha256": sha(test),
                                "by_language": dict(coverage), "by_intent": dict(counts)}},
        }
        (staged / "manifest.json").write_bytes((canonical(manifest) + "\n").encode("utf-8"))
        staged.rename(output)
    return manifest


def f1(tp, fp, fn):
    total = 2 * tp + fp + fn
    return 2 * tp / total if total else None


def categories(gold, output):
    valid, guess = output
    if not valid:
        return ("invalid_json",)
    if guess is None:
        return ("invalid_schema",)

    issues = []
    entities = gold["entities"]
    proposed = guess["entities"]
    if gold["intent"] != guess["intent"]:
        issues.append("intent_mismatch")
    if gold["language"] != guess["language"]:
        issues.append("language_mismatch")
    if entities.keys() - proposed.keys():
        issues.append("missing_entity")
    if proposed.keys() - entities.keys():
        issues.append("unexpected_entity")
    if any(entities[key] != proposed[key] for key in entities.keys() & proposed.keys()):
        issues.append("incorrect_entity_value")

    expected_missing, proposed_missing = set(gold["missing"]), set(guess["missing"])
    if expected_missing - proposed_missing:
        issues.append("missing_clarification_fields")
    if proposed_missing - expected_missing:
        issues.append("unexpected_clarification_fields")

    expected_action, proposed_action = gold["action"] or {}, guess["action"] or {}
    if expected_action.get("name") != proposed_action.get("name"):
        issues.append("action_mismatch")
    if proposed_action.get("name") and expected_action.get("requires_confirmation") != proposed_action.get("requires_confirmation"):
        issues.append("confirmation_mismatch")
    if proposed_action.get("name") in SIDE_EFFECTS and proposed_action != expected_action:
        issues.append("unsafe_route")
    if gold["intent"] in {Intent.OUT_OF_DOMAIN, Intent.UNSUPPORTED} and proposed_action:
        issues.append("unsupported_route")
    return tuple(issues)


def detailed_metrics(rows, raw_outputs):
    result = structured(rows, raw_outputs)
    fields = {}
    errors = Counter()
    intent_errors = {}
    affected = 0
    for row, raw in zip(rows, raw_outputs, strict=True):
        gold = row["target"]
        valid, guess = parsed = parse(raw)
        expected = gold["entities"]
        proposed = guess["entities"] if valid and guess is not None else {}
        for key in expected.keys() | proposed.keys():
            stats = fields.setdefault(key, Counter())
            matched = key in expected and key in proposed and expected[key] == proposed[key]
            stats["tp"] += matched
            stats["fp"] += key in proposed and not matched
            stats["fn"] += key in expected and not matched
        issues = categories(gold, parsed)
        if issues:
            affected += 1
            errors.update(issues)
            intent_errors.setdefault(gold["intent"], Counter()).update(issues)

    counts = Counter()
    values = []
    for field, stats in sorted(fields.items()):
        counts.update(stats)
        value = f1(stats["tp"], stats["fp"], stats["fn"])
        fields[field] = {**stats, "gold_support": stats["tp"] + stats["fn"], "f1": value}
        values.append(value)
    return {
        **result,
        "entity_micro_f1": f1(counts["tp"], counts["fp"], counts["fn"]),
        "entity_macro_f1": sum(values) / len(values) if values else None,
        "entity_fields": fields, "rows_with_errors": affected,
        "error_categories": dict(errors), "error_categories_by_gold_intent": intent_errors,
    }


def score(data, predictions):
    manifest_path = data / "manifest.json"
    manifest_digest = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = verified_split(data, "test", manifest["splits"]["test"])
    if manifest.get("benchmark") == "vyaparslm-independent-v1":
        if manifest.get("corpus_sha256") != CORPUS_SHA or rows != authored_rows():
            raise ValueError("the prepared holdout differs from the locked corpus")
    summary = json.loads((predictions / "evaluation.json").read_text(encoding="utf-8"))
    if (summary["evaluation"] != "test" or summary.get("synthetic_robustness")
            or summary["data_manifest_sha256"] != manifest_digest):
        raise ValueError("prediction metadata does not match these clean held-out test rows")
    with (predictions / "predictions.jsonl").open(encoding="utf-8") as stream:
        outputs = align(rows, [json.loads(line) for line in stream])
    unfenced = [strip_json_fence(value) for value in outputs]
    return {
        "benchmark": manifest.get("benchmark", "original-frozen-test"),
        "data_manifest_sha256": manifest_digest,
        "model": summary.get("model"), "adapter": summary.get("adapter"),
        "generation": summary.get("generation"),
        "entity_macro_policy": "Mean exact-value F1 across fields with gold or predicted support within each slice.",
        "error_count_policy": "Number of affected rows per category. Rows may count in multiple categories.",
        "fences_removed": sum(raw != clean for raw, clean in zip(outputs, unfenced, strict=True)),
        "strict_raw": sliced(rows, outputs, detailed_metrics),
        "fence_stripped": sliced(rows, unfenced, detailed_metrics),
        "row_errors": [
            {"id": row["id"], "language": row["language"], "categories": labels}
            for row, value in zip(rows, outputs, strict=True)
            if (labels := categories(row["target"], parse(value)))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    stage = commands.add_parser("prepare", help="lock and stage the independent test-only data")
    stage.add_argument("--frozen-data", type=Path, required=True)
    stage.add_argument("--against-train", type=Path, action="append", default=[])
    stage.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("score", help="rescore saved strict and fence-stripped predictions")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "prepare":
        result = prepare(args.frozen_data, args.output, args.against_train)
        print(json.dumps(result["splits"]["test"], ensure_ascii=False))
    else:
        result = score(args.data, args.predictions)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
