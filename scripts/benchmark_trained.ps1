[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Adapter,
    [Parameter(Mandatory)][string]$AdapterEvaluation,
    [Parameter(Mandatory)][string]$Output,
    [string]$Root = 'K:/VyaparSLM',
    [string]$Python,
    [string]$Data,
    [ValidateSet(12, 24)][int]$Prompts = 12,
    [switch]$NoGrammar
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (!$Python) { $Python = Join-Path $Root '.venv313/Scripts/python.exe' }
$repo = "$root/repo"
$base = "$root/assets/Qwen3-0.6B"
$frozenData = "$root/runs/data"
if (!$Data) { $Data = $frozenData }
$Data = (Resolve-Path -LiteralPath $Data).Path
$llama = "$root/assets/llama-b13056"
$converter = "$llama/source/convert_hf_to_gguf.py"
$quantizer = "$llama/bin/llama-quantize.exe"
$server = "$llama/bin/llama-server.exe"
$helperPath = Join-Path $PSScriptRoot 'benchmark_evidence.py'

$Adapter = (Resolve-Path -LiteralPath $Adapter).Path
$AdapterEvaluation = (Resolve-Path -LiteralPath $AdapterEvaluation).Path
$Output = [IO.Path]::GetFullPath($Output)
$runRoot = (Resolve-Path -LiteralPath "$root/runs").Path.TrimEnd('\', '/')
if (!$Output.StartsWith("$runRoot\", [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use a fresh output directory under the project runs directory'
}
if (Test-Path -LiteralPath $Output) { throw "Output directory already exists: $Output" }
foreach ($path in @($Python, $helperPath, "$Adapter/adapter_model.safetensors", "$Adapter/training.json",
        "$AdapterEvaluation/evaluation.json", "$AdapterEvaluation/predictions.jsonl", "$base/model.safetensors",
        "$Data/manifest.json", "$Data/test.jsonl", "$frozenData/manifest.json", "$frozenData/test.jsonl",
        $converter, $quantizer, $server)) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing prerequisite: $path" }
}

Set-Location -LiteralPath $repo
$env:PYTHONPATH = $repo
$env:USE_TF = '0'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HOME = "$root/cache/huggingface"
$env:TEMP = "$root/cache/temp"
$env:TMP = $env:TEMP

$logs = "$Output/logs"
New-Item -ItemType Directory -Path $logs | Out-Null
$events = [System.Collections.Generic.List[object]]::new()
function Write-Events {
    ConvertTo-Json -InputObject @($events.ToArray()) -Depth 12 |
        Set-Content -Encoding utf8 -LiteralPath "$Output/stages.json"
}
function Run-Stage {
    param([string]$Name, [string]$Executable, [string[]]$CliArgs)
    $logPath = "$logs/$Name.log"
    $start = [DateTimeOffset]::Now
    Write-Host "START $Name $($start.ToString('o'))"
    $status = 1
    try {
        & $Executable @CliArgs *> $logPath
        $status = $LASTEXITCODE
    } catch {
        $_ | Out-String | Add-Content -Encoding utf8 -LiteralPath $logPath
    }
    $event = [ordered]@{
        name = $Name
        executable = $Executable
        arguments = $CliArgs
        log = $logPath
        started = $start.ToString('o')
        elapsed_seconds = ([DateTimeOffset]::Now - $start).TotalSeconds
        exit_code = $status
    }
    $events.Add($event)
    Write-Events
    Write-Host "END $Name exit=$status elapsed=$([Math]::Round($event.elapsed_seconds, 1))s"
    if ($status -ne 0) { Get-Content -LiteralPath $logPath -Tail 35 | Write-Host }
    return ($status -eq 0)
}
function Check-File {
    param([string]$Variant, [string]$Pending)
    if (!(Test-Path -LiteralPath $Pending -PathType Leaf) -or (Get-Item -LiteralPath $Pending).Length -lt 4) {
        throw "Converter returned without a complete output file for $Variant"
    }
    $handle = [IO.File]::OpenRead($Pending)
    try {
        $prefix = [byte[]]::new(4)
        if ($handle.Read($prefix, 0, 4) -ne 4 -or [Text.Encoding]::ASCII.GetString($prefix) -cne 'GGUF') {
            throw "Missing GGUF header for $Variant"
        }
    } finally {
        $handle.Dispose()
    }
    Move-Item -LiteralPath $Pending -Destination "$export/vyaparslm-$Variant.gguf"
}

$selection = "$Output/benchmark-data"
if (!(Run-Stage 'prepare-parity' $Python @($helperPath, 'prepare', '--data', $Data,
        '--frozen-data', $frozenData, '--prompts', "$Prompts", '--adapter', $Adapter,
        '--adapter-evaluation', $AdapterEvaluation, '--output', $Output))) { exit 1 }

$export = "$Output/model"
if (!(Run-Stage 'merge' $Python @('-u', '-m', 'vyaparslm.export', '--model', $base, '--adapter', $Adapter,
        '--output', $export, '--threads', '4'))) { exit 1 }

# Benchmark the merged model in a new process and release it before conversion.
$benchmark = "$Output/benchmarks"
$mergedPassed = Run-Stage 'benchmark-merged' $Python @('-u', '-m', 'vyaparslm.model', '--model', "$export/merged",
    '--data', $selection, '--split', 'test', '--output', "$benchmark/merged", '--threads', '4',
    '--batch-size', '1', '--max-new-tokens', '112')

$f16 = "$export/vyaparslm-F16.gguf"
$f16Pending = "$export/vyaparslm-F16.pending.gguf"
$f16Passed = Run-Stage 'convert-F16' $Python @($converter, "$export/merged", '--outtype', 'f16', '--outfile', $f16Pending)
$complete = @{ F16 = $false; Q8_0 = $false; Q4_K_M = $false }
$inference = @{}
if ($f16Passed) {
    try { Check-File 'F16' $f16Pending; $complete.F16 = $true } catch { Write-Warning $_ }
}
if ($complete.F16) {
    foreach ($variant in @('Q8_0', 'Q4_K_M')) {
        $pending = "$export/vyaparslm-$variant.pending.gguf"
        if (Run-Stage "quantize-$variant" $quantizer @($f16, $pending, $variant, '4')) {
            try { Check-File $variant $pending; $complete[$variant] = $true } catch { Write-Warning $_ }
        }
    }
    foreach ($variant in @('F16', 'Q8_0', 'Q4_K_M')) {
        if (!$complete[$variant]) { continue }
        $inference[$variant] = Run-Stage "benchmark-$variant" $Python @('-u', '-m', 'vyaparslm.llama',
            '--server', $server, '--gguf', "$export/vyaparslm-$variant.gguf", '--tokenizer', "$export/merged", '--data', $selection,
            '--split', 'test', '--output', "$benchmark/$variant", '--threads', '4', '--context', '768',
            '--batch', '256', '--max-new-tokens', '112')
    }
}
if (!$NoGrammar -and $complete.Q4_K_M -and $inference.Q4_K_M) {
    $null = Run-Stage 'benchmark-Q4_K_M-constrained' $Python @('-u', '-m', 'vyaparslm.llama',
        '--server', $server, '--gguf', "$export/vyaparslm-Q4_K_M.gguf", '--tokenizer', "$export/merged",
        '--data', $selection, '--split', 'test', '--output', "$benchmark/Q4_K_M-constrained", '--threads', '4',
        '--context', '768', '--batch', '256', '--max-new-tokens', '112', '--constrained')
}
$sourceRevision = & git -C "$llama/source" rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Unable to read llama.cpp source revision' }
$reportPassed = Run-Stage 'report-evidence' $Python @($helperPath, 'report', '--base', $base, '--adapter', $Adapter,
    '--adapter-evaluation', $AdapterEvaluation, '--output', $Output, '--llama-commit', $sourceRevision)
if (!$reportPassed -or !$mergedPassed -or !$inference.F16 -or !$inference.Q8_0 -or !$inference.Q4_K_M) { exit 1 }
