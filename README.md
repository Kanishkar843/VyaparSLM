# VyaparSLM-0.6B

VyaparSLM is a CPU-first research project for routing English, Tamil and Tanglish small-business messages into validated JSON. It uses [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) in non-thinking mode. A small model makes local inference possible on a Windows laptop and keeps business messages on the machine when the local CLI is used.

A proposal contains the version `v`, one allowed `intent`, a `language`, extracted `entities`, an optional `action`, and a `missing` array. The application validates the exact relationship among the fields. Missing required entities suppress the proposed action. The validator requires confirmation for placing or cancelling an order. The project has no external action executor.

| Intent | Required entities for a proposal |
|---|---|
| `create_order` | `product`, positive integer `quantity` |
| `cancel_order`, `order_status` | `order_id` |
| `price_enquiry`, `availability_enquiry` | `product` |
| `delivery_enquiry` | `destination` |
| `greeting`, `thanks`, `out_of_domain`, `unsupported_action` | No proposal |

The following object is the expected result for “How much is the rice?”

```json
{"v":"1","intent":"price_enquiry","language":"en","entities":{"product":"rice"},"action":{"name":"price_enquiry","requires_confirmation":false},"missing":[]}
```

## Data and evidence

See the [data audit](docs/data_audit.md) for the pinned Hugging Face revision, usage of CC BY 4.0 translations, split strategy and mapping. MASSIVE primarily supplies greetings and unrelated assistant requests. Authored scenarios supply small-business actions and Tanglish. The [experiment ledger](docs/experiments.md) and [Windows CPU results](docs/results.md) contain measured results and scope. The small, synthetic business test set does not establish field reliability.

## CPU fine-tuning results

The research checkpoint `VyaparSLM-0.6B-r16-step64` (LoRA rank 16) completed **64 optimizer steps** on the Windows CPU using a 335-row training set. Checkpoint 64 won selection on 24 validation prompts. Both adapters saw the same prompts.

| Validation metric | Original adapter (step 56) | Rank-16 adapter (step 64) |
| --- | ---: | ---: |
| Raw intent accuracy | 8/24 (33.3%) | 15/24 (62.5%) |
| Schema-valid intent accuracy | 7/24 (29.2%) | 14/24 (58.3%) |
| Schema-valid responses | 21/24 (87.5%) | 23/24 (95.8%) |
| Entity micro-F1 | 0.000 | 0.000 |

The original 67-row test and a separate 54-row multilingual test measure how well the selected checkpoint generalizes. See the [experiment results](docs/results.md#data-balancing-and-cpu-tuning-experiment) and [machine-readable tuning summary](artifacts/cpu_improvement_summary.json).

<!-- rank16-holdout -->
### Held-out comparison

Scores use the raw replies. Contract intent requires both the correct intent and a schema-valid proposal. Semantic exact match requires the entire proposal to match.

| Holdout | Adapter | Correct intent | Contract intent | Valid JSON | Valid schema | Entity F1 | Semantic exact match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Original | 38/67 (56.7%) | 35/67 (52.2%) | 67/67 (100.0%) | 56/67 (83.6%) | 0.071 | 35/67 (52.2%) |
| Original | Rank 16 | 41/67 (61.2%) | 39/67 (58.2%) | 65/67 (97.0%) | 60/67 (89.6%) | 0.000 | 23/67 (34.3%) |
| Independent | Original | 16/54 (29.6%) | 13/54 (24.1%) | 53/54 (98.1%) | 44/54 (81.5%) | 0.326 | 10/54 (18.5%) |
| Independent | Rank 16 | 37/54 (68.5%) | 33/54 (61.1%) | 54/54 (100.0%) | 49/54 (90.7%) | 0.000 | 15/54 (27.8%) |

On the original holdout, intent routing improved, but exact proposals fell from 35 to 23. The rank-16 adapter returned empty entities throughout both holdouts. Two original-holdout replies repeated a JSON key and failed strict decoding. All Tanglish examples are synthetic.

<!-- /rank16-holdout -->

### Rank-16 CPU exports

All three GGUFs ran on the 16 GB Windows laptop with four CPU threads. The benchmark used the same 24 prompts for each format. Latency covers the full reply, with 23 warm requests per format.

| Format | Warm median | Warm p95 | Median generation | Correct intent | Schema-valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| F16 | 2.71 s | 2.97 s | 21.64 tok/s | 15/24 | 21/24 |
| Q8_0 | 2.69 s | 3.15 s | 36.18 tok/s | 15/24 | 21/24 |
| Q4_K_M | 1.51 s | 1.88 s | 47.55 tok/s | 14/24 | 18/24 |
| Q4_K_M with grammar | 1.53 s | 1.80 s | 44.47 tok/s | 14/24 | 23/24 |

All 37 project tests passed. Every GGUF run produced 24/24 strict JSON replies on this benchmark. The [full results](docs/results.md#matched-cpu-export-benchmark) include sampled peak RAM, cold performance, artifact hashes and the matched comparison with the original Q8_0 model.

## Original model results

Fine-tuning completed all 64 optimizer steps on the Windows CPU. The full-state resume from step 40 took **331.8 seconds**. Checkpoint **56** had the lowest validation loss (**0.1441**) and was selected before running the held-out test. All **21 tests** passed.

### Held-out evaluation

The selected adapter returned valid JSON for **67/67** requests and schema-valid proposals for **56/67 (83.6%)**. Intent accuracy counts a correct label in a decoded object. Contract intent accuracy also requires a schema-valid proposal.

| Test slice | Rows | Intent accuracy | Contract intent accuracy |
| --- | ---: | ---: | ---: |
| Overall | 67 | 56.7% | 52.2% |
| English | 28 | 78.6% | 67.9% |
| Tamil | 28 | 46.4% | 46.4% |
| Synthetic Tanglish | 11 | 27.3% | 27.3% |

The classical intent baseline reached **70.1%** on the same test set. Qwen zero-shot produced **0/67** schema-valid replies under strict raw scoring and **46/67** after removing one outer Markdown JSON fence. The fine-tuned adapter needed no fence removal. Its contract macro-F1 was **0.246**, entity F1 was **0.071**, and semantic exact match was **52.2%**. Clarification F1 was **0.000**, and the test recorded one unsafe-route error and one unsupported-route error.

On 33 paired synthetic prompts, spelling and punctuation changes reduced intent accuracy by **3.0 percentage points** and increased schema validity by **9.1 points**. The clean and perturbed runs used different batch groupings.

### CPU export benchmarks

The merged model and all three GGUFs passed inference checks on the same 12 prompts using four CPU threads. Timings are warm medians.

| GGUF | File size | Generation | Request latency | Schema-valid replies |
| --- | ---: | ---: | ---: | ---: |
| F16 | 1,198 MB | 19.78 tok/s | 3.57 s | 9/12 |
| Q8_0 | 639 MB | 40.34 tok/s | 2.80 s | 9/12 |
| Q4_K_M | 397 MB | 55.48 tok/s | 1.34 s | 6/12 |

See the [full experiment results](docs/results.md#resumed-training-and-trained-model-measurements) for artifact hashes, cold and warm first-response latency, and parity checks. The [machine-readable results](artifacts/windows_cpu_summary.json) include the evaluation and benchmark aggregates.

## Reproduce on Windows

Run from the repo root. This example keeps downloads, temporary files, the environment and model artifacts under a separate project directory. Python 3.13 and uv are needed. A pinned list for the measured Windows environment is included.

```powershell
$Root = 'K:/VyaparSLM'
New-Item -ItemType Directory -Force "$Root/cache/temp" | Out-Null
$env:TEMP = "$Root/cache/temp"
$env:TMP = $env:TEMP
$env:UV_CACHE_DIR = "$Root/cache/uv"
$env:UV_PYTHON_INSTALL_DIR = "$Root/cache/python"
$env:HF_HOME = "$Root/cache/huggingface"
$Py = "$Root/.venv313/Scripts/python.exe"
if (!(Test-Path $Py)) { uv venv --python 3.13 "$Root/.venv313" }
uv pip install --python $Py --torch-backend cpu -r requirements-windows-cpu.txt
$env:USE_TF = '0'
$env:PYTHONIOENCODING = 'utf-8'

$Data = "$Root/runs/data"
$Model = "$Root/assets/Qwen3-0.6B"
./scripts/fetch.ps1 -Root $Root
& $Py -m pytest -q
& $Py -m vyaparslm.data --massive "$Root/assets/massive" --output $Data --source-cap 16
& $Py -m vyaparslm.classical --data $Data --output "$Root/runs/classical"
& $Py -m vyaparslm.model --model $Model --data $Data --split test --output "$Root/runs/zero-shot"

& $Py -m vyaparslm.train --model $Model --data $Data --output "$Root/runs/smoke" --steps 2 --train-rows 16 --validation-rows 6 --checkpoint-every 2
& $Py -m vyaparslm.train --model $Model --data $Data --output "$Root/runs/train"
$Selected = (Get-Content -Raw "$Root/runs/train/training.json" | ConvertFrom-Json).best.adapter
$Adapter = "$Root/runs/train/$Selected"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --data $Data --split test --output "$Root/runs/evaluated"
& $Py -m vyaparslm.model --model $Model --adapter $Adapter --message 'Can you deliver to Chennai?'
```

To extend a training run, pass `--resume` with the last complete checkpoint, use the original output folder and set `--steps` beyond the checkpoint's step. Each checkpoint stores the adapter, optimizer state, RNG and manifest hash. To resume the saved step-40 run, set `--steps 64 --checkpoint-every 2 --validate-every 8 --min-available-mib 1024`. Recovery saves are independent of validation. The memory floor keeps the latest durable checkpoint if a scheduled validation cannot run safely. Selection uses lowest mean completion validation loss, with test evaluation reserved for the zero-shot baseline and the selected adapted model. The PEFT adapter uses rank 4 on Qwen3 query and value projections. The CPU trainer computes the loss only on assistant response positions and uses one unpadded example per microbatch.

If the final weight download repeatedly resets, run `& $Py scripts/fetch_weights.py --root $Root --workers 48`. The range downloader preserves progress between attempts and checks the complete file against the pinned Hugging Face SHA-256.

CPU evaluation times the first 12 requests individually and batches the remaining prompts in groups of four. Use `--batch-size 1` to time every request individually. Single-request timings exclude batch results. To compare the saved clean and perturbed predictions, run `python -m vyaparslm.diagnostics --data <prepared-data> --original <clean-run> --perturbed <perturbed-run> --output <new-report.json>`. The diagnostic checks row coverage and reports strict scoring separately from scoring after removal of a single outer JSON fence.

## Local export

Get a matching CPU release and source checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13056), then pass the checkout and extracted binary paths. Use a new export folder for each candidate.

```powershell
$Llama = "$Root/assets/llama-b13056"
$Quantizer = (Get-ChildItem "$Llama/bin" -Recurse -Filter llama-quantize.exe | Select-Object -First 1).FullName
$Server = (Get-ChildItem "$Llama/bin" -Recurse -Filter llama-server.exe | Select-Object -First 1).FullName
$Export = "$Root/runs/export"
& $Py -m vyaparslm.export --model $Model --adapter $Adapter --output $Export --llama-source "$Llama/source" --quantizer $Quantizer
foreach ($type in 'F16', 'Q8_0', 'Q4_K_M') {
    & $Py -m vyaparslm.llama --server $Server --tokenizer $Model --gguf "$Export/vyaparslm-$type.gguf" --data $Data --output "$Root/runs/gguf-$type"
}
```

To reproduce the matched export benchmark, first evaluate the frozen adapter on all 67 test rows. Pass that evaluation directory and a fresh output directory under `$Root/runs` to the benchmark script. It evaluates the merged model and three GGUF variants sequentially on the same 12 prompts.

```powershell
./scripts/benchmark_trained.ps1 -Root $Root -Adapter $Adapter -AdapterEvaluation "$Root/runs/evaluated" -Output "$Root/runs/benchmark-run"
```
Add `--constrained` to run a separate JSON grammar experiment. Pass `--robustness` to the Transformers evaluation command to test the authored rows with punctuation, casing and an injected typo outside annotated entity strings. ASR, customer data collection, business integrations, and financial transactions are outside the project. Logs can contain raw generated output and should stay local when evaluating private messages.
