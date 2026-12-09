"""Fine-tune a local Qwen3 LoRA adapter with completion-only CPU loss."""

import argparse
import json
import math
import random
import subprocess
import tempfile
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import psutil
import torch

from .data import read_split, sha
from .evaluation import stratified
from .model import configure, encode_prompt, environment, load, model_identity, write_summary
from .schema import canonical


@dataclass(frozen=True)
class Config:
    seed: int
    threads: int
    dtype: str
    max_seq: int
    rank: int
    alpha: int
    learning_rate: float
    accumulation: int
    steps: int
    checkpoint_every: int
    validation_rows: int
    train_rows: int
    gradient_checkpointing: bool
    stratified_first_epoch: bool = False

    def __post_init__(self):
        if self.dtype not in {"float32", "bfloat16"}:
            raise ValueError("unsupported training dtype")
        counts = (self.threads, self.max_seq, self.rank, self.alpha, self.accumulation, self.steps,
                  self.checkpoint_every, self.validation_rows, self.train_rows)
        if any(not isinstance(item, int) or item <= 0 for item in counts):
            raise ValueError("configuration counts must be positive integers")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")


def read_config(path):
    with path.open("rb") as stream:
        return Config(**tomllib.load(stream))


def encode_example(tokenizer, row, max_seq):
    prefix = encode_prompt(tokenizer, row["text"])
    answer = tokenizer(canonical(row["target"]), add_special_tokens=False)["input_ids"]
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end is None or end == tokenizer.unk_token_id:
        raise ValueError("expected Qwen3 chat termination token")
    answer = [*answer, end]
    if len(prefix) + len(answer) > max_seq:
        raise ValueError(f"example {row['id']} is too long for max_seq={max_seq}")
    return torch.tensor([prefix + answer]), len(prefix)


def loss_for(model, example, device="cpu"):
    tokens, prompt_length = example
    tokens = tokens.to(device)
    predict_indices = torch.arange(prompt_length - 1, tokens.shape[1] - 1, device=device)
    logits = model(input_ids=tokens, logits_to_keep=predict_indices, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), tokens[0, prompt_length:])


def git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def save_checkpoint(output, step, model, optimizer, report):
    path = output / f"checkpoint-{step:06d}"
    pending = Path(tempfile.mkdtemp(dir=output, prefix=".saving-"))
    model.save_pretrained(pending)
    torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state()}, pending / "trainer.pt")
    write_summary(pending / "training.json", report)
    pending.rename(path)
    return path


def selected_row(data, update, index, accumulation, seed, schedule, stratified_first_epoch=False):
    position = update * accumulation + index
    epoch, slot = divmod(position, len(data))
    if epoch not in schedule:
        order = list(range(len(data)))
        if epoch != 0 or not stratified_first_epoch:
            random.Random(seed + epoch).shuffle(order)
        schedule.clear()
        schedule[epoch] = order
    return data[schedule[epoch][slot]]


def warm_start_identity(path, config, base):
    prior = json.loads((path / "training.json").read_text(encoding="utf-8"))
    adapter = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if not base["weights_sha256"] or prior["base"] != base:
        raise ValueError("warm-start checkpoint base weights differ from the requested base")
    if (
        adapter["peft_type"] != "LORA"
        or adapter["task_type"] != "CAUSAL_LM"
        or adapter["r"] != config.rank
        or adapter["lora_alpha"] != config.alpha
        or set(adapter["target_modules"] or ()) != {"q_proj", "v_proj"}
        or adapter.get("rank_pattern")
        or adapter.get("alpha_pattern")
    ):
        raise ValueError("warm-start checkpoint requires matching LoRA rank, alpha, and target modules")
    return {
        "type": "adapter_only",
        "checkpoint": path.name,
        "source_step": prior["history"][-1]["step"],
        "adapter_sha256": sha(path / "adapter_model.safetensors"),
        "source_data_manifest_sha256": prior["data_manifest_sha256"],
    }


def train(args, config):
    from peft import LoraConfig, PeftModel, get_peft_model

    source = args.resume or args.warm_start_adapter
    if args.warm_start_adapter and (
        args.output.resolve().is_relative_to(args.warm_start_adapter.resolve())
        or (args.output.exists() and any(args.output.iterdir()))
    ):
        raise ValueError("adapter-only warm start requires a new or empty output directory outside the source checkpoint")

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    env = environment()
    start = perf_counter()
    base = model_identity(args.model)
    initialization = (
        warm_start_identity(args.warm_start_adapter, config, base)
        if args.warm_start_adapter else {"type": "base_model"}
    )
    tokenizer, model = load(args.model, dtype=config.dtype)
    model.config.use_cache = False
    for name in ("q_proj", "v_proj"):
        if not any(n.endswith(f".{name}") and isinstance(m, torch.nn.Linear) for n, m in model.named_modules()):
            raise ValueError(f"no Qwen3 linear module with suffix {name}")
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=config.rank, lora_alpha=config.alpha,
        lora_dropout=0, target_modules=["q_proj", "v_proj"], bias="none",
    )
    train_rows = stratified(read_split(args.data, "train"), config.train_rows, config.seed)
    val_rows = stratified(read_split(args.data, "validation"), config.validation_rows, config.seed)
    training = [encode_example(tokenizer, row, config.max_seq) for row in train_rows]
    validation = [encode_example(tokenizer, row, config.max_seq) for row in val_rows]
    if not training or not validation:
        raise ValueError("both the train and validation splits must be nonempty")
    manifest_hash = sha(args.data / "manifest.json")
    model = (PeftModel.from_pretrained(model, source, is_trainable=True, local_files_only=True)
             if source else get_peft_model(model, lora))
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    weights = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=config.learning_rate)
    report = {
        "config": asdict(config), "base": base, "commit": git_revision(), "initialization": initialization,
        "data_manifest_sha256": manifest_hash, "environment": env, "train_samples": len(training),
        "validation_samples": len(validation), "trainable_parameters": sum(param.numel() for param in weights),
        "target_modules": ["q_proj", "v_proj"], "best": None, "history": [],
    }
    validate_every = args.validate_every or config.checkpoint_every
    report["validation_every"] = validate_every
    report["minimum_available_bytes"] = args.min_available_mib * 1024**2
    step = 0
    if args.resume:
        prior = json.loads((args.resume / "training.json").read_text(encoding="utf-8"))
        permitted_changes = {"steps", "checkpoint_every"}
        if prior["base"] != report["base"] or prior["data_manifest_sha256"] != manifest_hash or any(
            (prior["config"].get(key, False) if key == "stratified_first_epoch" else prior["config"][key]) != value
            for key, value in report["config"].items() if key not in permitted_changes
        ):
            raise ValueError("resume configuration or dataset differs from checkpoint")
        state = torch.load(args.resume / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        report["history"], report["best"] = prior["history"], prior["best"]
        report["initialization"] = prior.get("initialization", initialization)
        step = report["history"][-1]["step"]
        if args.resume.resolve().parent != args.output.resolve() or step >= config.steps:
            raise ValueError("resume requires the original output directory and a higher step target")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob("checkpoint-*")) and not args.resume:
        raise ValueError("use an empty output folder or resume its checkpoint")
    start_step = step
    report["resumed_from_step"] = start_step if args.resume else None
    report["resume_type"] = "full_state" if args.resume else "adapter_only" if args.warm_start_adapter else None
    schedule = {}
    process = psutil.Process()
    minimum = report["minimum_available_bytes"]
    model.train()
    while step < config.steps:
        if minimum and psutil.virtual_memory().available < minimum:
            raise SystemExit(f"Available RAM is below {args.min_available_mib} MiB; last checkpoint remains resumable")
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for index in range(config.accumulation):
            example = selected_row(
                training, step, index, config.accumulation, config.seed, schedule, config.stratified_first_epoch,
            )
            loss = loss_for(model, example) / config.accumulation
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            batch_loss += loss.item()
            del loss
        torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        entry = {"step": step, "train_loss": batch_loss, "run_seconds": perf_counter() - start,
                 "working_set_bytes": process.memory_info().rss,
                 "available_ram_bytes": psutil.virtual_memory().available}
        report["history"].append(entry)
        pressure = minimum and entry["available_ram_bytes"] < minimum
        validation_due = step % validate_every == 0 or step == config.steps
        if pressure and validation_due:
            raise SystemExit(
                f"Low RAM before validation at global step {step}; resume from the last verified checkpoint"
            )
        if validation_due:
            model.eval()
            with torch.inference_mode():
                val_loss = sum(loss_for(model, row).item() for row in validation) / len(validation)
            model.train()
            entry["validation_loss"] = val_loss
            if report["best"] is None or val_loss < report["best"]["validation_loss"]:
                report["best"] = {"step": step, "validation_loss": val_loss, "adapter": f"checkpoint-{step:06d}"}
        if pressure or step % config.checkpoint_every == 0 or "validation_loss" in entry:
            checkpoint = save_checkpoint(args.output, step, model, optimizer, report)
            entry["checkpoint"] = checkpoint.name
            write_summary(args.output / "training.json", report)
        print(json.dumps(entry), flush=True)
        if pressure:
            raise SystemExit(f"Paused for low available RAM after saving global step {step}")
    report["run_seconds"] = perf_counter() - start
    report["run_steps"] = step - start_step
    write_summary(args.output / "training.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cpu.toml"))
    for name in ("model", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    starting_point = parser.add_mutually_exclusive_group()
    starting_point.add_argument("--resume", type=Path, help="restore a complete trainer checkpoint")
    starting_point.add_argument(
        "--warm-start-adapter", type=Path, help="start a new run from compatible LoRA weights with fresh optimizer state",
    )
    parser.add_argument("--validate-every", type=int, help="validation cadence independent of recovery saves")
    parser.add_argument("--min-available-mib", type=int, default=0, help="pause safely below this free physical RAM")
    integer_overrides = ("steps", "train-rows", "validation-rows", "checkpoint-every", "threads",
                         "rank", "alpha", "accumulation")
    for name in integer_overrides:
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--stratified-first-epoch", action="store_true", default=None,
                        help="visit the seeded stratified order before shuffling later epochs")
    args = parser.parse_args()
    if (args.validate_every is not None and args.validate_every < 1) or args.min_available_mib < 0:
        parser.error("validation cadence must be positive and memory floor must be nonnegative")
    overrides = {}
    for name in (*integer_overrides, "learning-rate"):
        key = name.replace("-", "_")
        if (value := getattr(args, key)) is not None:
            overrides[key] = value
    if args.stratified_first_epoch is not None:
        overrides["stratified_first_epoch"] = args.stratified_first_epoch
    config = replace(read_config(args.config), **overrides)
    configure(config.threads)
    train(args, config)


if __name__ == "__main__":
    main()
