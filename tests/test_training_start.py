import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
from safetensors.torch import load_file, save_file

from vyaparslm import train


def test_cli_overrides_lora_and_optimizer(monkeypatch):
    received = []
    monkeypatch.setattr(train, "configure", lambda threads: None)
    monkeypatch.setattr(train, "train", lambda args, config: received.append((args, config)))
    monkeypatch.setattr(sys, "argv", [
        "train", "--model", "base", "--data", "data", "--output", "run",
        "--rank", "8", "--alpha", "16", "--learning-rate", "0.0001", "--accumulation", "3",
    ])

    train.main()

    args, config = received[0]
    assert args.warm_start_adapter is None
    assert (config.rank, config.alpha, config.learning_rate, config.accumulation) == (8, 16, 0.0001, 3)


def test_adapter_only_warm_start_and_subsequent_exact_resume(tmp_path, monkeypatch):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.projections = torch.nn.ModuleDict({
                name: torch.nn.Linear(1, 1, bias=False) for name in ("q_proj", "v_proj")
            })

        def save_pretrained(self, folder):
            save_file(self.state_dict(), folder / "adapter_model.safetensors")

    base = {"revision": "fixture", "weights_sha256": "base-hash"}
    source = tmp_path / "checkpoint-000056"
    source.mkdir()
    TinyModel().save_pretrained(source)
    (source / "training.json").write_text(json.dumps({
        "base": base, "history": [{"step": 56}], "data_manifest_sha256": "prior-data",
    }))
    (source / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 4, "lora_alpha": 8,
        "target_modules": ["q_proj", "v_proj"],
    }))
    # The warm-start path must never read this.
    (source / "trainer.pt").write_bytes(b"invalid full-state checkpoint")
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text("{}")
    args = SimpleNamespace(
        model=tmp_path / "base", data=data, output=tmp_path / "run", resume=None,
        warm_start_adapter=source, validate_every=1, min_available_mib=0,
    )
    config = replace(train.read_config(Path("configs/cpu.toml")), steps=1, checkpoint_every=1)
    loaded = []

    def load_trainable(model, checkpoint, *, is_trainable, local_files_only):
        assert is_trainable and local_files_only
        loaded.append(checkpoint)
        model.load_state_dict(load_file(checkpoint / "adapter_model.safetensors"))
        return model

    row = {"id": 1, "source_type": "synthetic", "language": "en", "target": {"intent": "greeting"}}
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", load_trainable)
    monkeypatch.setattr(train, "model_identity", lambda path: base)
    monkeypatch.setattr(train, "load", lambda path, dtype: (None, TinyModel()))
    monkeypatch.setattr(train, "read_split", lambda folder, split: [row])
    monkeypatch.setattr(train, "encode_example", lambda tokenizer, example, max_seq: example)
    monkeypatch.setattr(train, "loss_for", lambda model, example: sum(p.square().sum() for p in model.parameters()))

    with pytest.raises(ValueError, match="matching LoRA rank"):
        train.train(args, replace(config, rank=8))
    train.train(args, config)
    first = json.loads((args.output / "training.json").read_text())
    assert first["resume_type"] == "adapter_only"
    assert first["initialization"]["source_step"] == 56
    assert first["initialization"]["adapter_sha256"] == train.sha(source / "adapter_model.safetensors")
    assert first["resumed_from_step"] is None
    assert [entry["step"] for entry in first["history"]] == [1]

    args.resume = args.output / "checkpoint-000001"
    args.warm_start_adapter = None
    train.train(args, replace(config, steps=2))
    final = json.loads((args.output / "training.json").read_text())
    state = torch.load(args.output / "checkpoint-000002" / "trainer.pt", weights_only=True)
    assert final["resume_type"] == "full_state"
    assert final["initialization"] == first["initialization"]
    assert final["resumed_from_step"] == 1
    assert [entry["step"] for entry in final["history"]] == [1, 2]
    assert {int(param["step"]) for param in state["optimizer"]["state"].values()} == {2}
    assert loaded == [source, args.resume]


def test_stratified_first_epoch_is_exactly_resumable():
    from vyaparslm.train import selected_row

    dataset = list("abcdefgh")
    state = {}
    actual = [
        selected_row(dataset, position // 2, position % 2, 2, 843, state, True)
        for position in range(16)
    ]
    assert actual[:8] == dataset
    assert sorted(actual[8:]) == dataset
    assert [
        selected_row(dataset, position // 2, position % 2, 2, 843, {}, True)
        for position in range(6, 16)
    ] == actual[6:]
