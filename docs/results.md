# Windows CPU experiment results

The run used a Windows 11 Home laptop with an Intel Core 7 150U, 10 physical cores, 12 logical processors, Intel integrated graphics and 15.72 GiB RAM. Windows Balanced power mode was active. CUDA was unavailable. The asset drive had about 137 GiB free during setup. The official model, dataset, environment downloads, raw predictions and checkpoints stayed on that drive.

MASSIVE contributed parallel English and Tamil greetings and selected out-of-domain utterances. The 127/66/67 train, validation and test splits include independently authored scenarios. The 67-row test contains 34 MASSIVE and 33 synthetic utterances. Results for natural Tanglish, real customer messages and the mixed-language class remain unmeasured. See [the audit](data_audit.md) and [classical baseline](experiments.md).

## Environment and provenance

Measured runtime used Python 3.13.2, PyTorch 2.9.1+cpu, Transformers 4.55.2 and PEFT 0.17.1. TRL 0.24.0 was present in the runtime path. Training used a completion-only PyTorch loop with PEFT so only target positions were projected to the full vocabulary.
The Qwen baseline started with 6.44 GiB available RAM. Base revision was `c1899de289a04d12100db370d81485cdf75e47ca` and model SHA-256 was `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
Prepared data manifest SHA-256 was `2f4b1603511c94d4ee9f5cb89a3a11a5a6eacc225c89f8412ef9becf21150043`. Evaluation used greedy decoding, Qwen non-thinking prompts, 4 threads and up to 112 generated tokens. Batch size was 4. The first 12 requests were timed individually. The clean pinned environment separately passed dependency checks and all 18 tests.

## LoRA

The smoke run completed 2 updates in 64.7 s on a 16-row pool. It used 573,440 trainable parameters and validated on 6 rows.
The smoke adapter reloaded in a fresh process and generated responses for 4 validation prompts.

## Test metrics

Raw intent credits a known intent in a decoded object. Contract accuracy and F1 require full schema validation. Entity metrics use exact key/value pairs. A dash marks an undefined value. The grammar comparison uses a matched subset.

| Run | n | Raw intent accuracy | Contract intent accuracy | Contract macro-F1 | Entity F1 | JSON valid | Schema valid | Semantic exact | Clarification F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen zero-shot | 67 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |

### Zero-shot by language and source

| Slice | n | Raw intent accuracy | Contract intent accuracy | Contract macro-F1 | Entity F1 | JSON valid | Schema valid | Semantic exact | Clarification F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| language/en | 28 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |
| language/ta | 28 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |
| language/tanglish | 11 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |
| source/massive | 34 | 0.0% | 0.0% | 0.000 | — | 0.0% | 0.0% | 0.0% | — |
| source/synthetic | 33 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |
| source_language/massive/en | 17 | 0.0% | 0.0% | 0.000 | — | 0.0% | 0.0% | 0.0% | — |
| source_language/massive/ta | 17 | 0.0% | 0.0% | 0.000 | — | 0.0% | 0.0% | 0.0% | — |
| source_language/synthetic/en | 11 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |
| source_language/synthetic/ta | 11 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |
| source_language/synthetic/tanglish | 11 | 0.0% | 0.0% | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% | 0.000 |

## CPU timing

Warm values are medians after removing the first request. Transformers measures first generated token. llama.cpp measures first nonempty streamed text. Working set is sampled after requests. Server startup includes loopback readiness. Model load is measured in a fresh process with ordinary Windows file caching. The full artifact includes warm percentiles, generated and prompt token lengths, and more slices.

| Run | Load s | First token/text ms | Warm token/text ms | Generation tok/s | Prompt tok/s | Request s | Working set MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen zero-shot | 4.38 | 4077.1 | 3434.4 | 2.64 | — | 24.39 | 2809.2 |

## Error analysis

- **Qwen zero-shot** — Rejected output categories leading Markdown fence (67). Largest remaining intent confusions none.

All 67 baseline responses used a Markdown JSON fence. The most common exact response appeared 41 times and echoed the prompt example. In a separate diagnostic, removing the single outer fence produced 68.7% schema-valid JSON and 6.0% raw intent accuracy. The primary measurements use the direct model output.

See [reproduction commands](../README.md) and the [machine-readable measurements](../artifacts/windows_cpu_summary.json). Individual raw predictions and model binaries stay local.

<!-- vyaparslm-continuation -->

## Resumed training and trained-model measurements

The starting checkpoint and the 127/66/67 frozen train, validation and test rows passed SHA-256 verification. The run reached global step 64 of 64. The recorded resume mode is full_state.
The continuation ran on Windows-11-10.0.26300-SP0 with Python 3.13.2, PyTorch 2.9.1+cpu, Transformers 4.55.2 and PEFT 0.17.1. The run started with 7.34 GiB of available RAM.
Recorded runtime for the latest attempt was 331.8 s and peak sampled process working set over continuation rows was 3.09 GiB. Rank 4 and accumulation 2 used the original training config.
Recovery checkpoints were saved every 2 updates, validation ran every 8 updates plus the final update, and the available RAM floor was 1024 MiB.
Validation selected `runs/qwen-train/checkpoint-000056` at global step 56 with mean completion loss 0.144121. The held-out scores use the frozen checkpoint.

### Held-out evaluation

Raw intent credits a known intent in a decoded object. Contract intent requires validation of the full proposal. The classical baseline supplies intent labels only. F1 values are shown as percentages.

| Run | Rows | Raw intent | Contract intent | Macro-F1 | Entity P | Entity R | Entity F1 | JSON valid | Schema valid | Exact match | Clarification F1 | Action accuracy | Unsafe routes | Unsupported routes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Classical intent labels | 67 | 70.1% | — | — | — | — | — | — | — | — | — | — | — | — |
| Qwen zero-shot strict raw | 67 | 0.0% | 0.0% | 0.0% | — | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| Qwen zero-shot fence diagnostic | 67 | 6.0% | 4.5% | 1.2% | — | — | 8.6% | 100.0% | 68.7% | 1.5% | — | — | — | — |
| Selected LoRA strict raw | 67 | 56.7% | 52.2% | 24.6% | 25.0% | 4.2% | 7.1% | 100.0% | 83.6% | 52.2% | 0.0% | 59.7% | 1 | 1 |
| Selected LoRA fence diagnostic | 67 | 56.7% | 52.2% | 24.6% | 25.0% | 4.2% | 7.1% | 100.0% | 83.6% | 52.2% | 0.0% | 59.7% | 1 | 1 |

Unwrap one complete outer Markdown json fence around an object. Score the result with the same JSON parser and schema.

#### Selected checkpoint strict raw by language and source

| Slice | Rows | Raw intent | Contract intent | Macro-F1 | Entity P | Entity R | Entity F1 | JSON valid | Schema valid | Exact match | Clarification F1 | Action accuracy | Unsafe routes | Unsupported routes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 28 | 78.6% | 67.9% | 28.9% | 100.0% | 12.5% | 22.2% | 100.0% | 82.1% | 67.9% | 0.0% | 67.9% | 0 | 0 |
| Tamil | 28 | 46.4% | 46.4% | 16.5% | 0.0% | 0.0% | 0.0% | 100.0% | 78.6% | 46.4% | 0.0% | 57.1% | 1 | 1 |
| Synthetic Tanglish | 11 | 27.3% | 27.3% | 22.2% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 27.3% | 0.0% | 45.5% | 0 | 0 |
| MASSIVE | 34 | 82.4% | 82.4% | 78.3% | — | — | — | 100.0% | 85.3% | 82.4% | — | 85.3% | 0 | 0 |
| Authored synthetic | 33 | 30.3% | 21.2% | 19.8% | 25.0% | 4.2% | 7.1% | 100.0% | 81.8% | 21.2% | 0.0% | 33.3% | 1 | 1 |

#### Selected checkpoint fence diagnostic by language and source

| Slice | Rows | Raw intent | Contract intent | Macro-F1 | Entity P | Entity R | Entity F1 | JSON valid | Schema valid | Exact match | Clarification F1 | Action accuracy | Unsafe routes | Unsupported routes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 28 | 78.6% | 67.9% | 28.9% | 100.0% | 12.5% | 22.2% | 100.0% | 82.1% | 67.9% | 0.0% | 67.9% | 0 | 0 |
| Tamil | 28 | 46.4% | 46.4% | 16.5% | 0.0% | 0.0% | 0.0% | 100.0% | 78.6% | 46.4% | 0.0% | 57.1% | 1 | 1 |
| Synthetic Tanglish | 11 | 27.3% | 27.3% | 22.2% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 27.3% | 0.0% | 45.5% | 0 | 0 |
| MASSIVE | 34 | 82.4% | 82.4% | 78.3% | — | — | — | 100.0% | 85.3% | 82.4% | — | 85.3% | 0 | 0 |
| Authored synthetic | 33 | 30.3% | 21.2% | 19.8% | 25.0% | 4.2% | 7.1% | 100.0% | 81.8% | 21.2% | 0.0% | 33.3% | 1 | 1 |

### Paired spelling and punctuation robustness

Held-out synthetic rows, paired by id and language.
Replace trailing sentence punctuation and add one ASCII casing and deletion typo outside string entity spans where possible.
Clean and perturbed runs can have different batch groupings.

#### Strict raw

Each cell shows clean → perturbed and the change in percentage points.

| Slice | Pairs | Raw intent | Contract intent | Schema validity | Entity F1 | Exact match | Clarification F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 33 | 30.3% → 27.3% (-3.0) | 21.2% → 24.2% (+3.0) | 81.8% → 90.9% (+9.1) | 7.1% → 19.4% (+12.2) | 21.2% → 18.2% (-3.0) | 0.0% → 0.0% (+0.0) |
| English | 11 | 54.5% → 54.5% (+0.0) | 27.3% → 45.5% (+18.2) | 63.6% → 90.9% (+27.3) | 22.2% → 40.0% (+17.8) | 27.3% → 27.3% (+0.0) | 0.0% → 0.0% (+0.0) |
| Tamil | 11 | 9.1% → 9.1% (+0.0) | 9.1% → 9.1% (+0.0) | 81.8% → 100.0% (+18.2) | 0.0% → 0.0% (+0.0) | 9.1% → 9.1% (+0.0) | 0.0% → 0.0% (+0.0) |
| Synthetic Tanglish | 11 | 27.3% → 18.2% (-9.1) | 27.3% → 18.2% (-9.1) | 100.0% → 81.8% (-18.2) | 0.0% → 0.0% (+0.0) | 27.3% → 18.2% (-9.1) | 0.0% → 0.0% (+0.0) |

#### Fence diagnostic

Each cell shows clean → perturbed and the change in percentage points.

| Slice | Pairs | Raw intent | Contract intent | Schema validity | Entity F1 | Exact match | Clarification F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 33 | 30.3% → 27.3% (-3.0) | 21.2% → 24.2% (+3.0) | 81.8% → 90.9% (+9.1) | 7.1% → 19.4% (+12.2) | 21.2% → 18.2% (-3.0) | 0.0% → 0.0% (+0.0) |
| English | 11 | 54.5% → 54.5% (+0.0) | 27.3% → 45.5% (+18.2) | 63.6% → 90.9% (+27.3) | 22.2% → 40.0% (+17.8) | 27.3% → 27.3% (+0.0) | 0.0% → 0.0% (+0.0) |
| Tamil | 11 | 9.1% → 9.1% (+0.0) | 9.1% → 9.1% (+0.0) | 81.8% → 100.0% (+18.2) | 0.0% → 0.0% (+0.0) | 9.1% → 9.1% (+0.0) | 0.0% → 0.0% (+0.0) |
| Synthetic Tanglish | 11 | 27.3% → 18.2% (-9.1) | 27.3% → 18.2% (-9.1) | 100.0% → 81.8% (-18.2) | 0.0% → 0.0% (+0.0) | 27.3% → 18.2% (-9.1) | 0.0% → 0.0% (+0.0) |

### Failures and limitations

- The prior attempt hit DefaultCPUAllocator while requesting 2,007,040 bytes during the step-46 rotary-attention forward pass. Recorded working set had declined before the failure, and the evidence does not establish a tensor leak.
- The resumed run released each loss after backward and cleared gradients before checkpoints and validation. Recovery saves ran every two updates, and validation stayed on the original eight-update cadence. The 1 GiB physical-memory floor did not trigger during Qwen training.
- External five-second measurements recorded minimum available commit of 12.95 GiB, minimum available physical RAM of 3.87 GiB, and peak sampled working set of 3.51 GiB.
- Replayed losses at steps 41–45 matched the earlier log. AdamW, CPU RNG, rank, data order, loss, sequence limit, and effective batch size were preserved. The launch used the trainer changes later committed as 8f4d7e5.

### Reproduction

```powershell
& $Py -m vyaparslm.train --model $Model --data $Data --output "$Root/runs/qwen-train" --resume "$Root/runs/qwen-train/checkpoint-000040" --steps 64 --checkpoint-every 2 --validate-every 8 --min-available-mib 1024
$Adapter = "$Root/runs/qwen-train/checkpoint-000056"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $Data --split test --output "$Root/runs/evaluated"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $Data --split test --robustness --output "$Root/runs/perturbed"
& $Py -m vyaparslm.diagnostics --data $Data --original "$Root/runs/evaluated" --perturbed "$Root/runs/perturbed" --output "$Root/runs/diagnostics.json"
```

### Git milestones

- `8f4d7e577dfc` Separate recovery checkpoints from validation cadence
- `f3c56a945783` Score strict outputs and paired synthetic perturbations
- `a62a0388e138` Record completed step 64 and validation-selected adapter

<!-- /vyaparslm-continuation -->
