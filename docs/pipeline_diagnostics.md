# Training pipeline diagnostics

The local Qwen3 tokenizer was checked against all 127 archived training rows and all 66 archived validation rows before candidate sweeps. The audit used the tokenizer and the template without loading model weights.

| Split | Rows | Combined tokens, including stop token | Above the 384-token limit | Tokenization or completion round-trip mismatches |
|---|---:|---:|---:|---:|
| Training | 127 | 234–325 | 0 | 0 |
| Validation | 66 | 234–312 | 0 | 0 |

The training prefix is the same rendered generation prompt used for inference, with `enable_thinking=False`. Qwen renders an empty thinking prelude before the answer. The trainer encodes canonical JSON separately and appends `<|im_end|>` (151645), which is among the model's configured EOS tokens. Joining the prompt and completion token IDs gave exactly the same IDs as tokenizing the combined string on every row in this audit. One unpadded row is processed at a time. No row exceeded the configured cap.

The completion spans are supervised from the last prompt position through the position before the stop token. The first JSON token and the stop token both contribute to loss. Earlier prompt positions contribute zero loss. Generation and training keep the empty thinking prelude in their input. The generated answer starts after the full rendered prompt.

## Candidate initialization

The default CPU configuration remains rank 4, alpha 8, learning rate 0.0002 and gradient accumulation of two. The CLI accepts `--rank`, `--alpha`, `--learning-rate` and `--accumulation`. Rank 8 or 16 candidates start from the base model. Short CPU sweeps should use a common row order, optimizer-step budget and validation set when comparing ranks.

A compatible checkpoint can initialize a fresh run with `--warm-start-adapter`. The saved adapter stays trainable and the requested base digest, rank, alpha and projection targets must match. The run starts at step zero with fresh AdamW state, RNG and data order derived from the configured seed. The source checkpoint step and adapter hash appear under `initialization` in results. Use a separate empty output directory.

`--resume` restores an existing run's adapter, AdamW and CPU RNG state, continuing from the saved step in the original output directory. The two start modes are mutually exclusive. If a warm-start run later resumes, its initial source provenance stays in the report.

Use `python -m vyaparslm.model --split validation --limit N` with the normal model, data and output arguments for bounded validation-only generation during candidate selection.
