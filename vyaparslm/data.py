"""Audit two pinned MASSIVE locales and build leakage-checked research splits."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .schema import build_target, canonical, parse

SPLITS = ("train", "validation", "test")
LANGUAGES = {"en-US": "en", "ta-IN": "ta"}
SEED = 843
SLOTS = re.compile(r"\[([^\[\]:]+?)\s*:\s*([^\[\]]+)\]")
INDICATORS = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\w)\+?\d[\d .()-]{7,}\d(?!\w)", re.I)
UNRELATED = {"play", "weather", "music", "audio", "news", "iot", "alarm"}
SUPPLEMENT = Path(__file__).with_name("business.json")


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(
        char if unicodedata.category(char)[0] in "LNM" else " " for char in text
    ).split())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_massive(folder):
    for locale, language in LANGUAGES.items():
        for split in SPLITS:
            path = folder / f"{locale}-{split}.parquet"
            source = pq.ParquetFile(path)
            metadata = json.loads(source.schema_arrow.metadata[b"huggingface"])["info"]["features"]
            labels = metadata["intent"]["names"]
            scenarios = metadata["scenario"]["names"]
            rows = source.read().to_pylist()
            for row in rows:
                actual_split = {"dev": "validation"}.get(row["partition"], row["partition"])
                if actual_split != split or row["locale"] != locale:
                    raise ValueError(f"unexpected official partition or locale in {path.name}")
                yield {
                    "id": row["id"], "split": split, "language": language,
                    "text": row["utt"], "annotated": row["annot_utt"],
                    "intent": labels[row["intent"]], "scenario": scenarios[row["scenario"]],
                }


def signatures(row):
    yield ("group", row["parent_id"])
    text = normalized(row["text"])
    if not text:
        return
    yield ("text", text)
    template = row.get("annotated", "")
    if SLOTS.search(template):
        pattern = SLOTS.sub(lambda match: f" slot{match[1].strip()} ", template)
        yield ("template", normalized(pattern))
    tokens = text.split()
    if len(tokens) >= 5:
        for index in range(len(tokens)):
            yield ("one_word", tuple(tokens[:index] + tokens[index + 1:]))


def conflicts(rows):
    groups = defaultdict(set)
    for row in rows:
        for key in signatures(row):
            groups[key].add(row["split"])
    return groups


def audit(folder, rows):
    files = sorted(folder.glob("*.parquet"))
    files.extend(p for name in ("CITATION.cff", "LICENSE", "README.md", "massive.py")
                 if (p := folder / name).is_file())
    locale_split = Counter(f"{r['language']}/{r['split']}" for r in rows)
    fields = Counter(key for row in rows for key, value in row.items() if value is None or value == "")
    slots = Counter(match[0].strip() for r in rows for match in SLOTS.findall(r["annotated"]))
    normalized_counts = Counter((r["language"], normalized(r["text"])) for r in rows)
    families = Counter(r["parent_id"] for r in rows)
    cross = Counter(key[0] for key, splits in conflicts(rows).items() if len(splits) > 1)
    return {
        "dataset": "AmazonScience/massive", "license": "CC-BY-4.0",
        "parquet_revision": "ed58ac423a2f4121720918bf5301577edce4ffd3",
        "input_files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files},
        "rows": len(rows), "official_counts": locale_split, "projected_fields": sorted(rows[0]),
        "source_columns": pq.ParquetFile(folder / "en-US-train.parquet").schema_arrow.names,
        "malformed_unicode_indicators": sum("\ufffd" in r["text"] or "\ufffd" in r["annotated"] for r in rows),
        "missing_fields": fields, "annotation_slot_counts": slots,
        "malformed_slot_rows": sum(
            "[" in SLOTS.sub("", r["annotated"]) or "]" in SLOTS.sub("", r["annotated"]) for r in rows
        ),
        "source_intent_counts": Counter(r["intent"] for r in rows),
        "phone_or_email_pattern_rows": sum(bool(INDICATORS.search(r["text"])) for r in rows),
        "normalized_duplicate_excess": sum(count - 1 for count in normalized_counts.values()),
        "two_locale_families": sum(count == 2 for count in families.values()),
        "source_cross_split_fingerprints": cross,
        "source_tamil_script_rows": sum(
            any("\u0b80" <= char <= "\u0bff" for char in r["text"]) for r in rows if r["language"] == "ta"
        ),
        "tanglish": "MASSIVE has no verified Tanglish label. Supplemental Tanglish is synthetic.",
    }


def read_supplement(path=SUPPLEMENT):
    groups = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    for group in groups:
        parent = f"business:{group['id']}"
        if parent in seen or group["split"] not in SPLITS:
            raise ValueError(f"invalid or duplicate scenario: {parent}")
        seen.add(parent)
        for i, (language, text, entities) in enumerate(group["examples"]):
            target = build_target(group["intent"], language, entities)
            if parse(canonical(target))[1] is None:
                raise ValueError(f"invalid target in {parent}")
            yield {
                "id": f"{parent}:{i}", "parent_id": parent, "text": text,
                "split": group["split"], "language": language, "source_type": "synthetic",
                "generation_method": "Codex-authored multilingual scenario", "target": target,
            }


def _candidate(row):
    if row["intent"] == "general_greet":
        return "greeting"
    if row["scenario"] in UNRELATED:
        return "out_of_domain"
    return None


def prepare(folder, destination, source_cap, supplement=SUPPLEMENT):
    source = list(read_massive(folder))
    for row in source:
        row["parent_id"] = f"massive:{row['id']}"
    report = audit(folder, source)
    synthetic = list(read_supplement(supplement))
    candidates = []
    for row in source:
        intent = _candidate(row)
        if intent and normalized(row["text"]) and not INDICATORS.search(row["text"]):
            candidates.append({
                **row, "source_type": "massive",
                "target": build_target(intent, row["language"], {}),
            })

    group_keys = defaultdict(set)
    for row in candidates:
        group_keys[row["parent_id"]].update(signatures(row))
    official = conflicts(source + synthetic)
    priority = {split: index for index, split in enumerate(SPLITS)}
    buckets = defaultdict(lambda: defaultdict(list))
    dropped = set()
    flagged = {row["parent_id"] for row in source if INDICATORS.search(row["text"])}
    for row in candidates:
        split, parent = row["split"], row["parent_id"]
        if parent in flagged or any(
            priority[other] > priority[split]
            for key in group_keys[parent] for other in official[key]
        ):
            dropped.add(parent)
            continue
        buckets[split, row["target"]["intent"]][parent].append(row)
    randomizer = random.Random(SEED)
    selected = synthetic.copy()
    for key, families in sorted(buckets.items()):
        complete = [family for _, family in sorted(families.items()) if len(family) == len(LANGUAGES)]
        randomizer.shuffle(complete)
        for family in complete[:source_cap]:
            selected.extend(family)
    leaked = {key[0] for key, splits in conflicts(selected).items() if len(splits) > 1}
    if leaked:
        raise ValueError(f"cross-split fingerprints in prepared data: {sorted(leaked)}")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "max_source_families_per_split_intent": source_cap,
                "filtered_candidate_families": len(dropped), "cross_split_fingerprints": [], "splits": {}}
    for split in SPLITS:
        rows = [row for row in selected if row["split"] == split]
        randomizer.shuffle(rows)
        dataset = destination / f"{split}.jsonl"
        dataset.write_text("".join(canonical({
            key: row[key] for key in row if key not in {"annotated", "scenario", "intent"}
        }) + "\n" for row in rows), encoding="utf-8")
        manifest["splits"][split] = {
            "rows": len(rows), "sha256": sha(dataset),
            "families": len({r["parent_id"] for r in rows}),
            "by_source": Counter(r["source_type"] for r in rows),
            "by_language": Counter(r["language"] for r in rows),
            "by_intent": Counter(r["target"]["intent"] for r in rows),
            "by_entity": Counter(k for r in rows for k in r["target"]["entities"]),
        }
    for name, data in (("data_audit.json", report), ("manifest.json", manifest)):
        (destination / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def read_split(folder, split):
    with (folder / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--massive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-cap", default=64, type=int)
    args = parser.parse_args()
    if args.source_cap < 0:
        parser.error("--source-cap must be nonnegative")
    print(json.dumps(prepare(args.massive, args.output, args.source_cap), indent=2))


if __name__ == "__main__":
    main()
