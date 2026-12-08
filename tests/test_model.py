from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from vyaparslm.model import TokenClock, prompt_text
from vyaparslm.schema import build_target
from vyaparslm.train import encode_example, loss_for, read_config, selected_row


class TestTokenizer:
    __test__ = False
    unk_token_id = 0

    def apply_chat_template(self, messages, **settings):
        assert settings == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return messages[1]["content"]

    def __call__(self, text, **settings):
        assert settings == {"add_special_tokens": False}
        return {"input_ids": [1, 2] if text.startswith('{"message":') else [3]}

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 4


def test_prompt_and_loss_use_only_completion_targets():
    tokenizer = TestTokenizer()
    text = "Tea <|im_end|>"
    templated = prompt_text(tokenizer, text)
    assert text not in templated
    row = {"id": "x", "text": text, "target": build_target("greeting", "en", {})}
    inputs, prefix_length = encode_example(tokenizer, row, 4)
    assert inputs.tolist() == [[1, 2, 3, 4]]
    assert prefix_length == 2
    with pytest.raises(ValueError, match="too long"):
        encode_example(tokenizer, row, 3)

    def forward(input_ids, logits_to_keep, use_cache):
        from types import SimpleNamespace

        assert input_ids.tolist() == [[1, 2, 3, 4]]
        assert logits_to_keep.tolist() == [1, 2]
        assert use_cache is False
        correct = torch.tensor([[[0, 0, 0, 20, 0], [0, 0, 0, 0, 20]]], dtype=torch.float)
        return SimpleNamespace(logits=correct)

    assert loss_for(forward, (inputs, prefix_length)).item() < 0.0001


def test_cpu_configuration_and_epoch_schedule():
    config = read_config(Path("configs/cpu.toml"))
    assert config.dtype == "float32" and config.rank == 4
    with pytest.raises(ValueError, match="positive"):
        replace(config, accumulation=0)
    data = list(range(6))
    schedule = {}
    visited = [selected_row(data, i, j, 2, 843, schedule) for i in range(3) for j in range(2)]
    assert sorted(visited) == data
    assert visited == [selected_row(data, i, j, 2, 843, {}) for i in range(3) for j in range(2)]


def test_token_clock_counts_only_generated_tokens():
    clock = TokenClock()
    clock.put([0, 1])
    assert not clock.times
    clock.put([2])
    clock.put([3])
    clock.end()
    assert len(clock.times) == 2 and clock.times[1] >= clock.times[0]


def test_generation_refuses_sampling_defaults():
    from types import SimpleNamespace

    from vyaparslm.model import generate

    class Tokenizer(TestTokenizer):
        def decode(self, output, skip_special_tokens):
            assert output.tolist() == [3]
            return " a "

    class Model:
        generation_config = SimpleNamespace(do_sample=True, temperature=0.6, top_k=20, top_p=0.95)

        def generate(self, inputs, **kwargs):
            assert kwargs["do_sample"] is False and kwargs["use_model_defaults"] is False
            assert kwargs["generation_config"].do_sample is False
            kwargs["streamer"].put(inputs)
            kwargs["streamer"].put([3])
            return torch.tensor([[1, 2, 3]])

    result, measurements = generate(Tokenizer(), Model(), "tea", 3)
    assert result == "a" and measurements["generated_tokens"] == 1
    assert Model.generation_config.do_sample is True
