"""Build an explicitly random tiny Qwen3 model with the official local tokenizer."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose an unused fixture output directory")
    torch.set_num_threads(2)
    torch.manual_seed(843)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.save_pretrained(args.output)
    config = Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, bos_token_id=151643,
        eos_token_id=151645, pad_token_id=151643, tie_word_embeddings=True,
    )
    Qwen3ForCausalLM(config).save_pretrained(args.output)
    print("Created a randomly initialized software-test fixture, separate from official Qwen weights.")


if __name__ == "__main__":
    main()
