# VyaparSLM-0.6B model card

This is a research project for offline small-business intent recognition, entity extraction, clarification and proposal validation. It targets English, Tamil script and Romanized Tamil-English. The base [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) is Apache 2.0, with source revision `c1899de289a04d12100db370d81485cdf75e47ca`.

The data combines CC BY 4.0 MASSIVE greetings and selected unrelated utterances with a small Codex-authored business corpus. MASSIVE localization pairs share original utterance IDs. Synthetic translations and similar scenario examples share a parent ID and a split. The narrow taxonomy and small test slices limit conclusions about dialects, spelling, store-specific products, mixed scripts and natural messages. See the [data audit](docs/data_audit.md) and [MASSIVE citation](https://arxiv.org/abs/2204.08582).

The CPU pipeline fits PEFT LoRA on query and value projections with completion-only cross-entropy. It chooses the adapter using validation loss. [The experiment ledger](docs/experiments.md) and [Windows CPU results](docs/results.md) record which runs completed, metric slices and local CPU measurements. [Reproduction steps](README.md) cover tokenizer formatting, training and local GGUF exports.

Use the deterministic validator before displaying or using a proposal. Order placement and cancellation require explicit confirmation. Route unsupported, low-quality or unclear results for manual review. The model provides no authorization to act and performs no external business operations. Deployment with customer data requires additional privacy review and validation on representative, consented examples.
