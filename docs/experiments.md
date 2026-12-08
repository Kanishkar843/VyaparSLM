# Experiment ledger

## Classical intent baseline

The character TF-IDF + LinearSVC model fit on all 127 prepared train rows. The validation split scored 0.6212 accuracy and about 0.29 macro-F1 across 66 rows. Test metrics below come from the frozen 67-row test split. Macro-F1 averages labels present in each slice. Languages with few examples and the concentration of out-of-domain examples in MASSIVE constrain interpretation.

| Test slice | Rows | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| All | 67 | 70.15% | 0.478 |
| English | 28 | 64.29% | 0.231 |
| Tamil | 28 | 89.29% | 0.692 |
| Synthetic Tanglish | 11 | 36.36% | 0.333 |
| MASSIVE, two mapped intents | 34 | 94.12% | 0.984 |
| Authored synthetic, all ten intents | 33 | 45.45% | 0.435 |
| Authored synthetic English | 11 | 27.27% | 0.179 |
| Authored synthetic Tamil | 11 | 72.73% | 0.640 |

The compressed model was 188,686 bytes. On the local Core 7 150U, fit took 39 ms and model load took 46 ms after Python imports. Single-row test prediction took a median 1.19 ms and p95 5.67 ms across 67 requests. These timings exclude Python imports and process startup. Full per-class metrics and the confusion matrices are in [classical.json](../artifacts/classical.json). This classifier supplies intent only.

## Pipeline integration

An explicitly random one-layer Qwen3 fixture with the official tokenizer exercised offline generation, completion-only LoRA training, writing a checkpoint, resuming its optimizer state, and reloading the adapter from a separate process. This test checks interfaces and files. The 0.6B weights and task metrics are tracked separately. Tokenization of all 260 prepared rows reached at most 325 combined tokens under the 384-token default.
