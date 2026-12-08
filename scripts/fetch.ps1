param(
    [Parameter(Mandatory = $true)]
    [string] $Root
)
$ErrorActionPreference = 'Stop'
$dataset = Join-Path $Root 'assets/massive'
$model = Join-Path $Root 'assets/Qwen3-0.6B'
New-Item -ItemType Directory -Force $dataset,$model | Out-Null

function Get-PinnedFile {
    param([string] $Uri, [string] $Path, [string] $Hash)
    if (Test-Path -LiteralPath $Path) {
        if ($Hash -and (Get-FileHash -LiteralPath $Path).Hash -ne $Hash) {
            throw "Existing file has an unexpected SHA-256 at $Path"
        }
        return
    }
    $pending = "$Path.part"
    curl.exe --fail --silent --show-error --location --retry 2 --connect-timeout 30 --max-time 900 --continue-at - --output $pending $Uri
    if ($LASTEXITCODE) { throw "Download interrupted at $Path. Re-run to resume from $pending." }
    if ($Hash -and (Get-FileHash -LiteralPath $pending).Hash -ne $Hash) {
        throw "Downloaded file has an unexpected SHA-256 at $pending"
    }
    Move-Item -LiteralPath $pending -Destination $Path
}

$parquetRevision = 'ed58ac423a2f4121720918bf5301577edce4ffd3'
$datasetOrigin = 'https://huggingface.co/datasets/AmazonScience/massive/resolve'
foreach ($locale in @('en-US', 'ta-IN')) {
    foreach ($split in @('train', 'validation', 'test')) {
        Get-PinnedFile "$datasetOrigin/$parquetRevision/$locale/$split/0000.parquet" (Join-Path $dataset "$locale-$split.parquet")
    }
}
$sourceRevision = 'ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740'
foreach ($file in @('LICENSE', 'README.md', 'CITATION.cff', 'massive.py')) {
    Get-PinnedFile "$datasetOrigin/$sourceRevision/$file" (Join-Path $dataset $file)
}

$modelOrigin = 'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca'
foreach ($file in @('LICENSE', 'README.md', 'config.json', 'generation_config.json',
                     'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')) {
    Get-PinnedFile "$modelOrigin/$file" (Join-Path $model $file)
}
Get-PinnedFile "$modelOrigin/model.safetensors" (Join-Path $model 'model.safetensors') 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
