"""Select matched local parity prompts and report measured trained artifacts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from vyaparslm.data import SEED, read_split, sha
from vyaparslm.evaluation import sliced, stratified, structured
from vyaparslm.schema import canonical, parse

VARIANTS = ("merged", "F16", "Q8_0", "Q4_K_M", "Q4_K_M-constrained")
REQUIRED_LANGUAGES = {"en", "ta", "tanglish"}
LEGACY_PROMPTS = 12
PROMPT_COUNTS = (LEGACY_PROMPTS, 24)
QUALITY_METRICS = ("schema_validity", "raw_intent_accuracy", "intent_accuracy")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def key(row):
    return row["id"], row["language"]


def read_predictions(run):
    with (run / "predictions.jsonl").open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def parity_subset(rows, prompts):
    """Keep the original parity set and extend it with the next seeded rows."""
    if prompts not in PROMPT_COUNTS or len(rows) < prompts:
        raise ValueError(f"cannot choose {prompts} prompts from {len(rows)} rows")
    keep = LEGACY_PROMPTS - 1
    clarification = next((row for row in rows[keep:] if row["target"]["missing"]), None)
    if clarification is None:
        raise ValueError("no clarification row available for the fixed parity set")
    extension = [row for row in rows[keep:] if key(row) != key(clarification)]
    selected = rows[:keep] + [clarification] + extension[:prompts - LEGACY_PROMPTS]
    return stratified(selected, None, SEED)


def frozen_test_sha(data):
    expected = read_json(data / "manifest.json")["splits"]["test"]["sha256"]
    if sha(data / "test.jsonl") != expected:
        raise ValueError("held-out file differs from its frozen manifest")
    return expected


def prepare(args):
    source_sha = sha(args.data / "manifest.json")
    test_sha = frozen_test_sha(args.data)
    if args.frozen_data and test_sha != frozen_test_sha(args.frozen_data):
        raise ValueError("staged held-out file differs from the original frozen split")
    adapter_report = read_json(args.adapter_evaluation / "evaluation.json")
    checkpoint = read_json(args.adapter / "training.json")
    if (adapter_report["adapter"] != args.adapter.name
        or adapter_report["data_manifest_sha256"] != source_sha
        or checkpoint["data_manifest_sha256"] != source_sha
        or adapter_report["model"] != checkpoint["base"]
        or adapter_report["evaluation"] != "test"
        or adapter_report.get("synthetic_robustness", False)
        or adapter_report["slices"]["all"]["n"] != 67):
        raise ValueError("a completed evaluation of the selected adapter on 67 untouched rows is required")
    declared_adapter_hash = adapter_report.get("adapter_sha256")
    if declared_adapter_hash and declared_adapter_hash != sha(args.adapter / "adapter_model.safetensors"):
        raise ValueError("the evaluation adapter hash differs from the selected checkpoint")
    rows = stratified(read_split(args.data, "test"), None, SEED)
    if len(rows) != 67:
        raise ValueError("held-out row count changed")
    if [key(row) for row in rows] != [key(row) for row in read_predictions(args.adapter_evaluation)]:
        raise ValueError("adapter predictions are misaligned with the frozen split")
    ordered = parity_subset(rows, args.prompts)
    languages = Counter(row["language"] for row in ordered)
    intents = Counter(row["target"]["intent"] for row in ordered)
    if (set(languages) != REQUIRED_LANGUAGES or "out_of_domain" not in intents
        or not any(row["target"]["action"] for row in ordered)
        or not any(row["target"]["missing"] for row in ordered)):
        raise ValueError("the fixed parity set lost expected language or routing coverage")
    subset = args.output / "benchmark-data"
    subset.mkdir()
    (subset / "test.jsonl").write_text(
        "".join(canonical(row) + "\n" for row in ordered), encoding="utf-8"
    )
    protocol = "first eleven seeded stratified test rows plus first subsequent clarification row; reapply seeded stratification to the fixed subset"
    if args.prompts != LEGACY_PROMPTS:
        protocol = "retain the original twelve parity rows, add the next seeded stratified test rows, then reapply seeded stratification"
    write_json(subset / "manifest.json", {
        "protocol": protocol,
        "seed": SEED, "n": len(ordered), "languages": languages, "intents": intents,
        "clarification_rows": sum(bool(row["target"]["missing"]) for row in ordered),
        "original_data_manifest_sha256": source_sha,
        "held_out_sha256": test_sha,
        "benchmark_split_sha256": sha(subset / "test.jsonl"),
        "selected_adapter_step": checkpoint["history"][-1]["step"],
        "adapter_sha256": sha(args.adapter / "adapter_model.safetensors"),
    })


def match(rows, predictions, expected):
    if not any(item["raw"].strip() for item in predictions):
        raise ValueError("benchmark generated no content")
    if [key(row) for row in rows] != [key(item) for item in predictions]:
        raise ValueError("benchmark request IDs or ordering differ")
    outputs = [item["raw"] for item in predictions]
    parsed = [parse(output)[1] for output in outputs]
    references = [parse(output)[1] for output in expected]
    return {
        "total": len(rows),
        "nonempty": sum(bool(output.strip()) for output in outputs),
        "same_greedy_output": sum(a == b for a, b in zip(outputs, expected, strict=True)),
        "same_valid_semantics": sum(a is not None and a == b for a, b in zip(parsed, references, strict=True)),
    }


def performance_summary(measured, predictions):
    first_text = "ttft_seconds" if "ttft_seconds" in measured["first_request"] else "time_to_first_text_seconds"
    warm = measured["warm"]
    memory_samples = [row["performance"]["working_set_bytes"] for row in predictions]
    throughput = warm.get("generation_tokens_per_second") or warm.get("tokens_per_second_after_first")
    return {
        "load_seconds": measured["load_seconds"],
        "first_metric": first_text,
        "cold_first_seconds": measured["first_request"][first_text],
        "warm_first_seconds": warm[first_text],
        "warm_request_seconds": warm["total_seconds"],
        "warm_generation_tokens_per_second": throughput,
        "warm_prompt_tokens_per_second": warm.get("prompt_tokens_per_second"),
        "sampled_peak_working_set_bytes": max(memory_samples),
        "working_set_samples": len(memory_samples),
    }


def quantization_deltas(records):
    """Compare unconstrained quantization with F16 on the identical prompt set."""
    if "F16" not in records:
        return {}
    reference = records["F16"]["slices"]["all"]
    return {
        variant: {
            metric: 100 * (records[variant]["slices"]["all"][metric] - reference[metric])
            for metric in QUALITY_METRICS
        }
        for variant in ("Q8_0", "Q4_K_M") if variant in records
    }


def report(args):
    from transformers import AutoTokenizer
    from vyaparslm.model import prompt_text

    model_dir = args.output / "model"
    provenance = read_json(model_dir / "export.json")
    provenance["llama_cpp_commit"] = args.llama_commit
    provenance["checkpoint_path"] = str(args.adapter)
    stages = {item["name"]: item for item in read_json(args.output / "stages.json")}
    if "merge" in stages:
        provenance["merge_command"] = [stages["merge"]["executable"], *stages["merge"]["arguments"]]

    subset = args.output / "benchmark-data"
    selection = read_json(subset / "manifest.json")
    subset_hash = sha(subset / "manifest.json")
    rows = stratified(read_split(subset, "test"), None, SEED)
    if len(rows) != selection["n"] or sha(subset / "test.jsonl") != selection["benchmark_split_sha256"]:
        raise ValueError("benchmark prompt file differs from its manifest")
    base_tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    merged_tokenizer = AutoTokenizer.from_pretrained(model_dir / "merged", local_files_only=True)
    same_prompt = all(prompt_text(base_tokenizer, row["text"]) == prompt_text(merged_tokenizer, row["text"])
                      for row in rows)
    base_template, merged_template = base_tokenizer.chat_template, merged_tokenizer.chat_template
    provenance["tokenizer_chat_template"] = {
        "benchmarks_use": "base/merged Qwen chat template rendered by Transformers before generation",
        "enable_thinking": False,
        "exact_template_equality": base_template == merged_template,
        "identical_rendered_prompts": same_prompt,
    }

    adapter_preds = {key(item): item["raw"] for item in read_predictions(args.adapter_evaluation)}
    expected = [adapter_preds[key(row)] for row in rows]
    records, errors = {}, {}
    for variant in VARIANTS:
        run = args.output / "benchmarks" / variant
        try:
            measured = read_json(run / "evaluation.json")
            if measured["data_manifest_sha256"] != subset_hash:
                raise ValueError("benchmark manifest differs")
            predictions = read_predictions(run)
            parity = match(rows, predictions, expected)
            records[variant] = {**measured, "parity_vs_adapter": parity,
                                "performance_summary": performance_summary(measured, predictions)}
        except (OSError, ValueError, KeyError) as error:
            errors[variant] = str(error)
    for variant in ("F16", "Q8_0", "Q4_K_M"):
        path = model_dir / f"vyaparslm-{variant}.gguf"
        if not path.is_file():
            continue
        digest = sha(path)
        command = stages["convert-F16" if variant == "F16" else f"quantize-{variant}"]
        record = records.get(variant)
        verified = bool(record and same_prompt and record["parity_vs_adapter"]["nonempty"] == len(rows)
                        and record["gguf_sha256"] == digest and record["model_bytes"] == path.stat().st_size)
        provenance["gguf"][variant] = {
            "name": path.name, "path": str(path), "bytes": path.stat().st_size, "sha256": digest,
            "type": variant, "command": [command["executable"], *command["arguments"]],
            "inference_verified": verified,
        }
    provenance["merged_artifact"] = {
        "path": str(model_dir / "merged" / "model.safetensors"),
        "bytes": (model_dir / "merged" / "model.safetensors").stat().st_size,
        "sha256": provenance["merged"]["weights_sha256"],
        "inference_verified": bool("merged" in records and same_prompt
                                   and records["merged"]["parity_vs_adapter"]["nonempty"] == len(rows)),
    }
    reference = sliced(rows, expected, structured)
    comparison = {
        "protocol": {"threads": 4, "max_new_tokens": 112, "sampling": False, "thinking": False,
                     "first_request": f"cold; remaining {len(rows) - 1} are warm", "gguf_prompt_cache": False,
                     "working_set_method": "maximum process RSS sampled after each cold and warm request",
                     "adapter_reference": "matching rows from the completed held-out test; the clarification row may have been batched",
                     "timestamps": "Transformers time to token; llama.cpp time to nonempty streamed text"},
        "subset": selection, "adapter_reference_slices": reference, "variants": records, "errors": errors,
        "quantized_minus_f16_percentage_points": quantization_deltas(records),
    }
    write_json(args.output / "export.json", provenance)
    write_json(args.output / "benchmark.json", comparison)
    if not same_prompt:
        raise ValueError("merged tokenizer did not reproduce the fixed prompts")
    for name, record in records.items():
        print(name, json.dumps(record["parity_vs_adapter"]))
    print(f"Measured {len(records)} variants on {len(rows)} fixed prompts")
    required = ("F16", "Q8_0", "Q4_K_M")
    if (not provenance["merged_artifact"]["inference_verified"]
            or not all(provenance["gguf"].get(item, {}).get("inference_verified") for item in required)):
        raise ValueError("one or more required trained variants failed integrity or inference verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ("prepare", "report"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--adapter", type=Path, required=True)
        command.add_argument("--adapter-evaluation", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--frozen-data", type=Path)
            command.add_argument("--prompts", type=int, choices=PROMPT_COUNTS, default=LEGACY_PROMPTS)
        else:
            command.add_argument("--base", type=Path, required=True)
            command.add_argument("--llama-commit", required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else report)(args)


if __name__ == "__main__":
    main()
