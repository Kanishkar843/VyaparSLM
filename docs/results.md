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

### Trained exports

All variants derive from the same selected adapter. llama.cpp revision `d7e1e799b8d5c0c510b6656e079df62fe4f889ac`.

| Format | Project-relative path | Bytes | SHA-256 | Inference |
| --- | --- | --- | --- | --- |
| F16 | `runs/continuation/exports/model/vyaparslm-F16.gguf` | 1,198,182,240 | `55028b793627c5a5b9f1bd76b79be457af49ac735dc9b5faf0992a151e8f8517` | Verified |
| Q8_0 | `runs/continuation/exports/model/vyaparslm-Q8_0.gguf` | 639,446,880 | `b40d4da1eb9bc0c94806487d3d25b254329fe9e4225b3a1f64dfc72c8b2895be` | Verified |
| Q4_K_M | `runs/continuation/exports/model/vyaparslm-Q4_K_M.gguf` | 396,704,608 | `b438a60baee7df7d9b003ae0fb06db32e2562239f57d3bb40192af4bffc79ab5` | Verified |
The merged Transformers model occupies 2,384,234,968 bytes. Its SHA-256 is 06f48d9e4b8c274316c9db61914fb21018a3743577ba1901c46a6eab50b5848b.
- Merge `$Root\.venv313\Scripts\python.exe -u -m vyaparslm.export --model $Root/assets/Qwen3-0.6B --adapter $Root\runs\qwen-train\checkpoint-000056 --output $Root\runs\continuation\exports/model --threads 4`
- F16 `$Root\.venv313\Scripts\python.exe $Root/assets/llama-b13056/source/convert_hf_to_gguf.py $Root\runs\continuation\exports/model/merged --outtype f16 --outfile $Root\runs\continuation\exports/model/vyaparslm-F16.pending.gguf`
- Q8_0 `$Root/assets/llama-b13056/bin/llama-quantize.exe $Root\runs\continuation\exports/model/vyaparslm-F16.gguf $Root\runs\continuation\exports/model/vyaparslm-Q8_0.pending.gguf Q8_0 4`
- Q4_K_M `$Root/assets/llama-b13056/bin/llama-quantize.exe $Root\runs\continuation\exports/model/vyaparslm-F16.gguf $Root\runs\continuation\exports/model/vyaparslm-Q4_K_M.pending.gguf Q4_K_M 4`

### CPU benchmarks and export quality

The fixed parity prompt set is shared across runs. Load means fresh process load. Cold latency is the first request after load. Warm values are medians over later requests. Transformers measures first generated token and llama.cpp measures first streamed text.

| Run | Prompts | Load s | Cold first ms | Warm first ms | Generation tok/s | Prompt tok/s | Request s | Working set MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| merged | 12 | 0.58 | 2191.0 | 1881.0 | 7.54 | — | 5.66 | 2737.8 |
| F16 | 12 | 0.98 | 1252.9 | 1806.0 | 19.78 | 120.89 | 3.57 | 1317.6 |
| Q8_0 | 12 | 1.37 | 1695.3 | 1941.9 | 40.34 | 113.19 | 2.80 | 786.4 |
| Q4_K_M | 12 | 1.67 | 693.0 | 790.5 | 55.48 | 280.44 | 1.34 | 759.8 |
| Q4_K_M-constrained | 12 | 1.65 | 764.1 | 1002.9 | 46.05 | 240.38 | 1.63 | 656.0 |

| Run | Rows | Raw intent | Contract intent | Macro-F1 | Entity P | Entity R | Entity F1 | JSON valid | Schema valid | Exact match | Clarification F1 | Action accuracy | Unsafe routes | Unsupported routes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| merged | 12 | 58.3% | 41.7% | 23.8% | 0.0% | 0.0% | 0.0% | 100.0% | 75.0% | 41.7% | 0.0% | 50.0% | 0 | 0 |
| F16 | 12 | 58.3% | 41.7% | 23.8% | 0.0% | 0.0% | 0.0% | 100.0% | 75.0% | 41.7% | 0.0% | 50.0% | 0 | 0 |
| Q8_0 | 12 | 58.3% | 41.7% | 23.8% | 0.0% | 0.0% | 0.0% | 100.0% | 75.0% | 41.7% | 0.0% | 50.0% | 0 | 0 |
| Q4_K_M | 12 | 41.7% | 16.7% | 14.3% | 0.0% | 0.0% | 0.0% | 100.0% | 50.0% | 16.7% | 0.0% | 25.0% | 1 | 1 |
| Q4_K_M-constrained | 12 | 41.7% | 16.7% | 14.3% | 0.0% | 0.0% | 0.0% | 100.0% | 50.0% | 16.7% | 0.0% | 25.0% | 1 | 1 |

The adapter was loaded by a fresh Python process for the held-out evaluation. Quantized outputs can differ from FP32 outputs.

| Run | Prompts | Nonempty responses | Exact text agreement | Valid semantic agreement |
| --- | --- | --- | --- | --- |
| merged | 12 | 12 | 12 | 9 |
| F16 | 12 | 12 | 12 | 9 |
| Q8_0 | 12 | 12 | 11 | 8 |
| Q4_K_M | 12 | 12 | 5 | 4 |
| Q4_K_M-constrained | 12 | 12 | 5 | 4 |

### QA

Pinned Windows environment tests passed 21 and failed 0.

### Failures and limitations

- The prior attempt hit DefaultCPUAllocator while requesting 2,007,040 bytes during the step-46 rotary-attention forward pass. Recorded working set had declined before the failure, and the evidence does not establish a tensor leak.
- The resumed run released each loss after backward and cleared gradients before checkpoints and validation. Recovery saves ran every two updates, and validation stayed on the original eight-update cadence. The 1 GiB physical-memory floor did not trigger during Qwen training.
- External five-second measurements recorded minimum available commit of 12.95 GiB, minimum available physical RAM of 3.87 GiB, and peak sampled working set of 3.51 GiB.
- Replayed losses at steps 41–45 matched the earlier log. AdamW, CPU RNG, rank, data order, loss, sequence limit, and effective batch size were preserved. The launch used the trainer changes later committed as 8f4d7e5.
- Final QA reloaded checkpoint optimizer state at steps 40, 56 and 64 and checked all 112 AdamW step counters at each checkpoint. The selected adapter and the evaluation base hashes matched the frozen selection. The artifact size, SHA-256 and inference checks passed independently for all three GGUFs.
- The embedded chat template from each of the three GGUF metadata headers matched the official base and merged tokenizer templates exactly. Timed requests rendered the template with thinking disabled.

### Reproduction

```powershell
& $Py -m vyaparslm.train --model $Model --data $Data --output "$Root/runs/qwen-train" --resume "$Root/runs/qwen-train/checkpoint-000040" --steps 64 --checkpoint-every 2 --validate-every 8 --min-available-mib 1024
$Adapter = "$Root/runs/qwen-train/checkpoint-000056"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $Data --split test --output "$Root/runs/evaluated"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $Data --split test --robustness --output "$Root/runs/perturbed"
& $Py -m vyaparslm.diagnostics --data $Data --original "$Root/runs/evaluated" --perturbed "$Root/runs/perturbed" --output "$Root/runs/diagnostics.json"
./scripts/benchmark_trained.ps1 -Root $Root -Adapter $Adapter -AdapterEvaluation "$Root/runs/evaluated" -Output "$Root/runs/benchmark-run"
```

### Git milestones

- `8f4d7e577dfc` Separate recovery checkpoints from validation cadence
- `f3c56a945783` Score strict outputs and paired synthetic perturbations
- `a62a0388e138` Record completed step 64 and validation-selected adapter
- `c4ffb59d29cb` Keep scheduled validation intact on low-memory pauses
- `c75a3bc925fe` Publish trained held-out and paired robustness results

<!-- /vyaparslm-continuation -->

<!-- vyaparslm-improvement -->

## Data balancing and CPU tuning experiment

Run on the existing Windows CPU workflow with the pinned Qwen3-0.6B base and seed 843. The prior release reached global step 64 and selected checkpoint 56. An exact replay of steps 57 through 64 matched the saved training losses and final validation loss. This reprise used a copy of checkpoint 56.

The replay's step-64 training loss was 0.0892 and validation loss was 0.1691. All 5 training-sample forwards had finite completion-only loss. See [data diagnostics](data_diagnostics.md) and [pipeline diagnostics](pipeline_diagnostics.md).

Training grew from 127 to 335 examples with 208 authored additions. Every intent-language group has at least 10 rows in the augmented pool. The original 66 validation and 67 test rows stayed byte-for-byte identical. Validation has zero gold clarification cases. The independent 54-row holdout was authored separately and passed overlap checks against original and augmented training. All Tanglish measurements use synthetic examples.

### Validation-only sweep

The CPU budget used three compound configurations. This screen varies rank, learning rate, initialization and accumulation across configurations, so individual effects cannot be isolated. All trials used the seeded stratified first-pass order and one unpadded row per microbatch. Rank 16 accumulated four rows per update. The other trials accumulated two. Rank 4 initialized from the existing step-56 adapter with fresh optimizer state. Ranks 8 and 16 initialized from the base weights.

Selection used a fixed 24-row stratified validation subset. The weighted score was 45% contract intent macro-F1, 30% entity micro-F1, 15% raw intent macro-F1 and 10% schema validity. The original held-out and independent scores do not enter selection.

| Configuration | Rank / alpha | LR | Effective batch | Updates | Last train loss | Validation loss | Raw intent | Contract intent | Entity F1 | Schema validity | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior selected adapter | 4 / 8 | 0.0002 | 2 | 56 | — | 0.1441 | 33.3% | 29.2% | 0.000 | 87.5% | 0.1872 |
| warm-r4 | 4 / 8 | 0.0002 | 2 | 12 | 0.2062 | 0.1490 | 41.7% | 33.3% | 0.111 | 87.5% | 0.2514 |
| base-r8 | 8 / 16 | 0.0005 | 2 | 12 | 0.3405 | 0.1874 | 29.2% | 25.0% | 0.000 | 91.7% | 0.2175 |
| base-r16 | 16 / 32 | 0.001 | 4 | 12 | 0.1827 | 0.1834 | 50.0% | 20.8% | 0.211 | 25.0% | 0.2701 |

The winning run consumed 256 example exposures, including 256 distinct examples from the training pool. Recorded training time for this run was 2508.4 seconds including its screen and continuation.

The winning screen was **base-r16**. It resumed from its own step 12 through step 64. Final selection compared the screen checkpoint, the lowest validation-loss checkpoint and the final checkpoint on the same validation prompts. The selected checkpoint was **checkpoint-000064** with score **0.4436**. The final update logged training loss 0.0799 and validation loss 0.0950.

| Candidate | Raw intent | Contract intent | Entity F1 | Schema validity | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: |
| checkpoint-000012 | 50.0% | 20.8% | 0.211 | 25.0% | 0.2701 |
| checkpoint-000048 | 62.5% | 58.3% | 0.000 | 95.8% | 0.4081 |
| checkpoint-000064 | 62.5% | 58.3% | 0.000 | 95.8% | 0.4436 |

### Before vs after on held-out data

Strict scoring uses the model's reply as returned. Entity F1 requires an exact field and value match. Macro entity F1 averages observed fields. Fence-stripped scores, source slices and errors by intent are recorded in the aggregate JSON.

| Test / model | n | Raw intent | Contract intent | Contract macro-F1 | Entity micro-F1 | Entity macro-F1 | JSON valid | Schema valid | Semantic exact | Clarification F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen / baseline | 67 | 56.7% | 52.2% | 0.246 | 0.071 | 0.045 | 100.0% | 83.6% | 52.2% | 0.000 |
| frozen / candidate | 67 | 61.2% | 58.2% | 0.565 | 0.000 | 0.000 | 97.0% | 89.6% | 34.3% | 0.105 |
| independent / baseline | 54 | 29.6% | 24.1% | 0.241 | 0.326 | 0.362 | 98.1% | 81.5% | 18.5% | 0.000 |
| independent / candidate | 54 | 68.5% | 61.1% | 0.632 | 0.000 | 0.000 | 100.0% | 90.7% | 27.8% | 0.417 |

| Test / language | n | Raw intent before → after | Entity micro-F1 before → after | Schema valid before → after |
| --- | ---: | ---: | ---: | ---: |
| frozen / en | 28 | 78.6% → 85.7% | 0.222 → 0.000 | 82.1% → 78.6% |
| frozen / ta | 28 | 46.4% → 39.3% | 0.000 → 0.000 | 78.6% → 96.4% |
| frozen / tanglish | 11 | 27.3% → 54.5% | 0.000 → 0.000 | 100.0% → 100.0% |
| independent / en | 18 | 55.6% → 100.0% | 0.625 → 0.000 | 83.3% → 83.3% |
| independent / ta | 18 | 11.1% → 44.4% | 0.000 → 0.000 | 72.2% → 100.0% |
| independent / tanglish | 18 | 22.2% → 61.1% | 0.308 → 0.000 | 88.9% → 88.9% |

The most frequent frozen errors were unexpected clarification fields (35), intent mismatch (21), missing entity (19), action mismatch (17), invalid schema (5), invalid json (2). An example may have several error categories.

The most frequent independent errors were unexpected clarification fields (31), missing entity (23), action mismatch (21), intent mismatch (16), invalid schema (5), missing clarification fields (4). An example may have several error categories.

The selected adapter produced empty entity objects throughout both holdouts. The 24 validation prompts contained 15 labeled entity fields across 13 rows, and the checkpoint also produced zero extracted fields there. In contrast, 108 of the 256 training examples it saw had at least one populated entity. Two original-holdout replies repeated the `missing` key, which the strict JSON decoder rejects. Correctly routing an intent frequently left the corresponding business action incomplete.

### Matched CPU export benchmark

Four CPU threads, the same 24 prompts, greedy non-thinking generation and a 112-token cap. Warm statistics use 23 requests. Peak working set is the maximum of request-time samples.

| Format | Size bytes | SHA-256 | Verified |
| --- | ---: | --- | --- |
| F16 | 1,198,182,240 | `4b639a1f7d91fa462078c9758cb21c394ea5dc67a8a69ed6c6dd49299f6d1421` | Yes |
| Q8_0 | 639,446,880 | `03570b147b8edde3144dffff0f23305ef5b2d7e296bfd25198219cf3769dd9e9` | Yes |
| Q4_K_M | 396,704,608 | `0e2d5afd09901376ac371497d9b35b9dc59e31c7644af8fee37b507513550777` | Yes |

| Format | Load s | Cold first s | Warm first median s | Warm tok/s | Median request s | p95 request s | Peak sampled GiB | Raw intent | Schema validity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| merged | 0.873 | 1.949 | 1.793 | 7.77 | 5.352 | 5.865 | 2.68 | 62.5% | 87.5% |
| F16 | 1.179 | 1.261 | 1.402 | 21.64 | 2.715 | 2.973 | 1.29 | 62.5% | 87.5% |
| Q8_0 | 0.749 | 1.711 | 1.931 | 36.18 | 2.691 | 3.151 | 0.77 | 62.5% | 87.5% |
| Q4_K_M | 0.767 | 0.785 | 0.918 | 47.55 | 1.513 | 1.877 | 0.74 | 58.3% | 75.0% |
| Q4_K_M-constrained | 0.864 | 0.839 | 0.921 | 44.47 | 1.526 | 1.802 | 0.74 | 58.3% | 95.8% |

Q8_0 changed raw intent by +0.0 percentage points and schema validity by +0.0 points relative to F16 on the matched prompts.

Q4_K_M changed raw intent by -4.2 percentage points and schema validity by -12.5 points relative to F16 on the matched prompts.

On these same 24 prompts, prior Q8_0 warm generation was 34.09 tok/s with 3.012 s median and 3.357 s p95 total latency. The tuned Q8_0 was 36.18 tok/s with 2.691 s median and 3.151 s p95.

The pinned Windows environment passed all 37 tests.

### Reproduce the local experiment

From the repo root, define the pinned Python and Windows project paths as in the README. Stage the added rows and the verified independent holdout using the commands in their respective data guides. Use fresh output directories for generation and export.

~~~powershell
$DataV2 = "$Root/runs/data-augmented"
$Holdout = "$Root/runs/improvement/independent-v1-checked"
$Rank16 = "$Root/runs/improvement/base-r16"
& $Py -m vyaparslm.train --model $Model --data $DataV2 --output $Rank16 --train-rows 335 --steps 12 --rank 16 --alpha 32 --learning-rate 0.001 --accumulation 4 --stratified-first-epoch --checkpoint-every 4 --validate-every 12 --min-available-mib 768
& $Py -m vyaparslm.model --model $Model --adapter "$Rank16/checkpoint-000012" --data $DataV2 --split validation --limit 24 --batch-size 6 --timed-rows 1 --output "$Root/runs/improvement/rank16-validation"
& $Py -m vyaparslm.train --model $Model --data $DataV2 --output $Rank16 --resume "$Rank16/checkpoint-000012" --train-rows 335 --steps 64 --rank 16 --alpha 32 --learning-rate 0.001 --accumulation 4 --stratified-first-epoch --checkpoint-every 4 --validate-every 16 --min-available-mib 768
$Adapter = "$Rank16/checkpoint-000064"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $DataV2 --split test --output "$Root/runs/improvement/frozen-replay"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $Holdout --split test --batch-size 6 --timed-rows 1 --output "$Root/runs/improvement/holdout-replay"
& $Py -m vyaparslm.independent score --data $Holdout --predictions "$Root/runs/improvement/holdout-replay" --output "$Root/runs/improvement/holdout-replay-score.json"
./scripts/benchmark_trained.ps1 -Root $Root -Data $DataV2 -Prompts 24 -Adapter $Adapter -AdapterEvaluation "$Root/runs/improvement/frozen-replay" -Output "$Root/runs/improvement/exports-replay"
~~~

See [the CPU sweep configuration](../configs/cpu_improvement.json), [the locked holdout instructions](independent_evaluation.md) and [machine-readable measurements](../artifacts/cpu_improvement_summary.json).

<!-- /vyaparslm-improvement -->
