# Implementation plan

The initial main branch contains a README. The target machine runs Windows 11 Home with a Core 7 150U, 10 physical cores, 12 logical processors and about 15.7 GiB of usable RAM. Intel integrated graphics are present. Use CPU PyTorch and keep source assets, dependency caches and experiment outputs on the project drive.

1. Audit the English and Tamil MASSIVE Parquet files and validate the official split assignments. Identify translated, repeated and templated examples before selecting training rows.
2. Build a strict proposal schema and a small domain dataset with independent author-written scenario groups per split. Use MASSIVE for greetings and selected unrelated assistant requests only. Report results for MASSIVE and the synthetic scenarios separately.
3. Run a character TF-IDF baseline and a local Qwen3 zero-shot baseline before fitting an adapter. Fit rank-4 LoRA in a smoke run, then use measured throughput to size a pilot and a validation-selected training run.
4. Reload the adapter in a fresh process, measure on the held-out sets, export locally and compare CPU GGUF candidates when the environment supports it. Commit measured summaries and reproducible commands to main.
