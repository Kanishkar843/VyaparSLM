"""Load local Qwen3 weights and generate non-thinking JSON proposals."""

import argparse
import copy
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import SEED, read_split, sha
from .evaluation import noisy_synthetic, sliced, stratified, structured, timings
from .schema import canonical, parse

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS_SHA = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
SYSTEM = (
    "Route a store message. Answer ONLY a single JSON object like "
    '{"v":"1","intent":"price_enquiry","language":"en","entities":{"product":"tea"},'
    '"action":{"name":"price_enquiry","requires_confirmation":false},"missing":[]}. '
    "Language: en English, ta Tamil script, tanglish Romanized Tamil-English, mixed, or unknown. "
    "Intent and required entities: create_order(product,quantity), cancel_order(order_id), "
    "order_status(order_id), price_enquiry(product), availability_enquiry(product), "
    "delivery_enquiry(destination). Copy entity text, with positive integer quantity. "
    "List absent required fields in missing, and use action:null if any are missing. "
    "For complete actions use the intent as the name, and confirmation true only for create or cancel. "
    "For greeting, thanks, unsupported_action (unavailable store operation), or out_of_domain "
    "(unrelated to the store), use entities:{}, action:null, missing:[]."
)


def messages(text):
    user = canonical({"message": text}).replace("<", r"\u003c")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def prompt_text(tokenizer, text):
    return tokenizer.apply_chat_template(
        messages(text), tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def encode_prompt(tokenizer, text):
    return tokenizer(prompt_text(tokenizer, text), add_special_tokens=False)["input_ids"]


def configure(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def load(model_path, adapter=None, dtype="float32"):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=getattr(torch, dtype),
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return tokenizer, model


class TokenClock:
    def __init__(self):
        self.times = []
        self.skipped_prompt = False

    def put(self, value):
        if self.skipped_prompt:
            self.times.append(perf_counter())
        self.skipped_prompt = True

    def end(self):
        pass


def greedy_config(model):
    settings = copy.deepcopy(model.generation_config)
    settings.do_sample = False
    settings.temperature = None
    settings.top_p = None
    settings.top_k = None
    settings.use_cache = True
    return settings


@torch.inference_mode()
def generate_batch(tokenizer, model, texts, max_new_tokens):
    prompts = [prompt_text(tokenizer, text) for text in texts]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    output = model.generate(
        **inputs, generation_config=greedy_config(model),
        max_new_tokens=max_new_tokens, do_sample=False, use_model_defaults=False,
    )[:, inputs["input_ids"].shape[1]:]
    return [text.strip() for text in tokenizer.batch_decode(output, skip_special_tokens=True)]


@torch.inference_mode()
def generate(tokenizer, model, text, max_new_tokens):
    start = perf_counter()
    ids = encode_prompt(tokenizer, text)
    inputs = torch.tensor([ids], dtype=torch.long)
    clock = TokenClock()
    output = model.generate(
        inputs, attention_mask=torch.ones_like(inputs), generation_config=greedy_config(model),
        max_new_tokens=max_new_tokens, streamer=clock, do_sample=False, use_model_defaults=False,
    )[0, len(ids):]
    end = perf_counter()
    timings_row = {
        "prompt_tokens": len(ids), "generated_tokens": len(output), "total_seconds": end - start,
        "ttft_seconds": clock.times[0] - start if clock.times else None,
        "tokens_per_second_after_first": (
            (len(clock.times) - 1) / (clock.times[-1] - clock.times[0]) if len(clock.times) > 1 else None
        ),
        "working_set_bytes": psutil.Process().memory_info().rss,
    }
    return tokenizer.decode(output, skip_special_tokens=True).strip(), timings_row


def model_identity(path):
    weights = path / "model.safetensors"
    digest = sha(weights) if weights.is_file() else None
    return {"revision": REVISION if digest == WEIGHTS_SHA else None, "weights_sha256": digest}


def environment():
    libraries = {}
    for name in ("torch", "transformers", "peft", "trl", "scikit-learn", "psutil", "pyarrow"):
        try:
            libraries[name] = torch.__version__ if name == "torch" else version(name)
        except PackageNotFoundError:
            libraries[name] = None
    return {
        "os": platform.platform(), "python": platform.python_version(),
        "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
        "available_ram_bytes": psutil.virtual_memory().available, "total_ram_bytes": psutil.virtual_memory().total,
        "cuda": torch.cuda.is_available(), "libraries": libraries,
    }


def write_summary(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args):
    before = environment()
    start = perf_counter()
    tokenizer, model = load(args.model, args.adapter, args.dtype)
    load_seconds = perf_counter() - start
    if args.message is not None:
        raw, metrics = generate(tokenizer, model, args.message, args.max_new_tokens)
        _, proposal = parse(raw)
        print(json.dumps({"proposal": proposal, "validation": "valid" if proposal else "invalid",
                          "performance": metrics}, indent=2, ensure_ascii=False))
        return

    inputs = read_split(args.data, args.split)
    rows = stratified(noisy_synthetic(inputs) if args.robustness else inputs, args.limit, SEED)
    if not rows:
        raise ValueError("selected split has no rows")
    args.output.mkdir(parents=True, exist_ok=True)
    outputs, times = [], []
    timed_rows = len(rows) if args.batch_size == 1 else min(args.timed_rows, len(rows))
    evaluation_start = perf_counter()
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
        for i in range(timed_rows):
            row = rows[i]
            raw, measured = generate(tokenizer, model, row["text"], args.max_new_tokens)
            outputs.append(raw)
            times.append(measured)
            predictions.write(canonical({"id": row["id"], "language": row["language"],
                                         "raw": raw, "performance": measured}) + "\n")
            predictions.flush()
        for i in range(timed_rows, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            batch_text = [row["text"] for row in batch]
            predictions_batch = generate_batch(tokenizer, model, batch_text, args.max_new_tokens)
            outputs.extend(predictions_batch)
            for row, raw in zip(batch, predictions_batch, strict=True):
                predictions.write(canonical({"id": row["id"], "language": row["language"],
                                             "raw": raw, "performance": None}) + "\n")
            predictions.flush()
    evaluation_seconds = perf_counter() - evaluation_start
    summary = {
        "evaluation": args.split, "synthetic_robustness": args.robustness, "limit": args.limit, "seed": SEED,
        "model": model_identity(args.model), "adapter": args.adapter.name if args.adapter else None,
        "data_manifest_sha256": sha(args.data / "manifest.json"), "environment": before,
        "generation": {"max_new_tokens": args.max_new_tokens, "sampling": False, "thinking": False,
                       "threads": args.threads, "dtype": args.dtype, "evaluation_batch_size": args.batch_size},
        "load_seconds": load_seconds, "evaluation_seconds": evaluation_seconds,
        "timed_single_requests": len(times), "first_request": times[0],
        "warm": {key: timings([item[key] for item in times[1:] if item[key] is not None])
                 for key in times[0]},
        "slices": sliced(rows, outputs, structured),
    }
    write_summary(args.output / "evaluation.json", summary)
    print(json.dumps({"n": len(rows), "load_seconds": load_seconds,
                      "schema_validity": summary["slices"]["all"]["schema_validity"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--timed-rows", type=int, default=12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--message")
    mode.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--robustness", action="store_true", help="evaluate perturbed synthetic rows only")
    args = parser.parse_args()
    if args.data and not args.output:
        parser.error("--data requires --output")
    if min(args.threads, args.max_new_tokens, args.batch_size, args.timed_rows,
           args.limit if args.limit is not None else 1) < 1:
        parser.error("thread, sample and token counts must be positive")
    configure(args.threads)
    run(args)


if __name__ == "__main__":
    main()
