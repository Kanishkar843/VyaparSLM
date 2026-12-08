"""Merge a local LoRA adapter and optionally convert and quantize with llama.cpp."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .data import sha
from .model import configure, load, model_identity, write_summary


def quantize(binary, reference, output, scheme):
    subprocess.run([str(binary), str(reference), str(output), scheme], check=True)


def run(args):
    if args.output.exists():
        raise FileExistsError("select an output directory that does not yet exist")
    checkpoint = json.loads((args.adapter / "training.json").read_text(encoding="utf-8"))
    identity = model_identity(args.model)
    if checkpoint["base"] != identity:
        raise ValueError("base weights do not match the training checkpoint")
    tokenizer, model = load(args.model, args.adapter, args.dtype)
    merged_model = model.merge_and_unload(safe_merge=True)
    merged = args.output / "merged"
    merged_model.save_pretrained(merged)
    tokenizer.save_pretrained(merged)
    del merged_model, model
    summary = {
        "base": identity, "checkpoint": args.adapter.name, "commit": checkpoint["commit"],
        "data_manifest_sha256": checkpoint["data_manifest_sha256"],
        "adapter_sha256": sha(args.adapter / "adapter_model.safetensors"),
        "merged": model_identity(merged), "merge_dtype": args.dtype, "gguf": {},
    }
    report = args.output / "export.json"
    write_summary(report, summary)
    if not args.llama_source:
        return
    revision = subprocess.run(
        ["git", "-C", str(args.llama_source), "rev-parse", "HEAD"], text=True,
        capture_output=True, check=True,
    ).stdout.strip()
    summary["llama_cpp_commit"] = revision
    converter = args.llama_source / "convert_hf_to_gguf.py"
    reference = args.output / "vyaparslm-F16.gguf"
    subprocess.run(
        [sys.executable, str(converter), str(merged), "--outtype", "f16", "--outfile", str(reference)],
        check=True,
    )
    for scheme in ("F16", "Q8_0", "Q4_K_M"):
        item = args.output / f"vyaparslm-{scheme}.gguf"
        if scheme != "F16":
            if not args.quantizer:
                break
            quantize(args.quantizer.resolve(), reference, item, scheme)
        summary["gguf"][scheme] = {"name": item.name, "bytes": item.stat().st_size, "sha256": sha(item)}
        write_summary(report, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--llama-source", type=Path)
    parser.add_argument("--quantizer", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    if args.quantizer and not args.llama_source:
        parser.error("--quantizer requires --llama-source")
    if args.threads < 1:
        parser.error("--threads must be positive")
    configure(args.threads)
    run(args)


if __name__ == "__main__":
    main()
