"""Stage authored examples alongside a hash-verified prepared train split."""

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import SPLITS, normalized, read_split, sha, signatures
from .schema import canonical, parse

LANGUAGES = {"en", "ta", "tanglish"}


def fingerprint_keys(rows):
    return {key for row in rows for key in signatures(row)}


def verify_original(original):
    manifest_path = original / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = {}
    for split in SPLITS:
        path = original / f"{split}.jsonl"
        expected = manifest["splits"][split]
        if sha(path) != expected["sha256"]:
            raise ValueError(f"{split} digest disagrees with the original manifest")
        rows[split] = read_split(original, split)
        if len(rows[split]) != expected["rows"]:
            raise ValueError(f"{split} count disagrees with the original manifest")
    return manifest, rows


def validate_synthetic(examples, original):
    if not examples:
        raise ValueError("synthetic training corpus is empty")
    originals = [row for rows in original.values() for row in rows]
    ids = {row["id"] for row in originals}
    texts = {normalized(row["text"]) for row in original["train"]}
    holdout_keys = fingerprint_keys(original["validation"] + original["test"])
    for row in examples:
        row_id = row["id"]
        if row["split"] != "train" or row["source_type"] != "synthetic":
            raise ValueError(f"{row_id} must be an authored train row")
        if row["language"] not in LANGUAGES or row["language"] != row["target"]["language"]:
            raise ValueError(f"{row_id} has an invalid or inconsistent language")
        if parse(canonical(row["target"]))[1] != row["target"]:
            raise ValueError(f"{row_id} target violates the action schema")
        text = row["text"]
        for field, value in row["target"]["entities"].items():
            anchored = value in text if isinstance(value, str) else re.search(rf"(?<!\d){value}(?!\d)", text)
            if not anchored:
                raise ValueError(f"{row_id} has an entity without an exact surface form for {field}")
        norm = normalized(text)
        if not norm or norm in texts or row_id in ids:
            raise ValueError(f"{row_id} has an empty or duplicate text or ID")
        overlapping = sorted({kind for kind, key in signatures(row) if (kind, key) in holdout_keys})
        if overlapping:
            raise ValueError(f"{row_id} shares {', '.join(overlapping)} fingerprints with a held-out split")
        ids.add(row_id)
        texts.add(norm)


def describe_train(rows, path):
    return {
        "rows": len(rows), "sha256": sha(path),
        "families": len({row["parent_id"] for row in rows}),
        "by_source": Counter(row["source_type"] for row in rows),
        "by_language": Counter(row["language"] for row in rows),
        "by_intent": Counter(row["target"]["intent"] for row in rows),
        "by_entity": Counter(key for row in rows for key in row["target"]["entities"]),
        "by_intent_language": Counter(f"{row['target']['intent']}/{row['language']}" for row in rows),
        "clarification_rows": sum(bool(row["target"]["missing"]) for row in rows),
    }


def stage(original, synthetic, output):
    if output.exists():
        raise FileExistsError(f"augmented output already exists: {output}")
    manifest, originals = verify_original(original)
    with synthetic.open(encoding="utf-8") as stream:
        examples = [json.loads(line) for line in stream]
    validate_synthetic(examples, originals)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".staging-augmentation-") as temp:
        pending = Path(temp) / "dataset"
        pending.mkdir()
        for split in SPLITS:
            shutil.copyfile(original / f"{split}.jsonl", pending / f"{split}.jsonl")
        train_path = pending / "train.jsonl"
        original_bytes = train_path.read_bytes()
        with train_path.open("ab") as stream:
            if original_bytes and not original_bytes.endswith(b"\n"):
                stream.write(b"\n")
            for row in examples:
                stream.write((canonical(row) + "\n").encode("utf-8"))
        manifest["augmentation"] = {
            "original_manifest_sha256": sha(original / "manifest.json"),
            "original_train_rows": len(originals["train"]),
            "original_train_sha256": manifest["splits"]["train"]["sha256"],
            "synthetic_rows": len(examples),
            "synthetic_sha256": sha(synthetic),
            "holdout_fingerprint_overlap": [],
        }
        manifest["splits"]["train"] = describe_train(originals["train"] + examples, train_path)
        (pending / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        pending.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="frozen prepared dataset directory")
    parser.add_argument("--synthetic", type=Path, required=True, help="new, training-only authored JSONL")
    parser.add_argument("--output", type=Path, required=True, help="new local augmented runtime directory")
    args = parser.parse_args()
    report = stage(args.original, args.synthetic, args.output)
    print(json.dumps(report["augmentation"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
