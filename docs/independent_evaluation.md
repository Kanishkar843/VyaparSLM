# Independent evaluation v1

This locked holdout contains 54 synthetic, independently written scenarios, with 18 each in English, Tamil and Tanglish. Each language covers all ten routing intents. The scenarios use equipment, catering and event supply vocabulary. They include complete requests, missing required fields, unsupported store actions and unrelated questions. The Tanglish examples are authored research cases. They do not measure naturally occurring customer Tanglish.

The corpus has distinct example and parent identifiers. Preparation checks the original frozen manifest and every split digest, then checks example families, normalized exact text and one-word signatures for overlap. The holdout directory contains only a test split. The trainer requires both train and validation data. An optional repeatable `--against-train` verifies additional training manifests and checks their train rows before writing the holdout. These checks detect mechanical overlap and cannot rule out all semantic similarities.

Run from the checkout with the pinned environment.

```powershell
$Root = 'K:/VyaparSLM'
$Py = "$Root/.venv313/Scripts/python.exe"
$Holdout = "$Root/runs/independent-v1"
$Evaluation = "$Root/runs/independent-v1-evaluation"
& $Py -m vyaparslm.independent prepare --frozen-data "$Root/runs/data" --output $Holdout
& $Py -m vyaparslm.model --model "$Root/assets/Qwen3-0.6B" --adapter $Adapter --data $Holdout --split test --output $Evaluation
& $Py -m vyaparslm.independent score --data $Holdout --predictions $Evaluation --output "$Evaluation/offline.json"
```

Freeze the candidate using validation before generating independent holdout predictions. Keep the prepared holdout, raw predictions and per-example scoring report out of training and model selection. Compare the original frozen test and independent holdout in separate rows.

Offline scoring checks complete ID and language coverage and reports exact-value entity precision, recall, micro-F1 and per-field macro-F1. Macro-F1 averages fields with a prediction or gold value in the slice. An invalid proposal earns no entity credit. Error counts are multilabel and include formatting, schema, intent, language, missing or unexpected fields, incorrect entity values, clarification, and routing. The strict score uses direct output. A diagnostic removes at most one complete outer Markdown JSON fence and uses the same parser and schema. The offline report contains no prompt or prediction text.
