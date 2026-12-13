param(
    [int]$ExistingExtractorPid = 0,
    [int]$Workers = 6
)

$ErrorActionPreference = 'Stop'
$backend = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $backend
$python = Join-Path $backend '.venv\Scripts\python.exe'
$data = Join-Path $backend 'data\processed\viesign_full'
$manifest = Join-Path $data 'si447.csv'
$features = Join-Path $data 'si447_landmarks.npz'
$artifact = Join-Path $backend 'models\artifacts\si447_lstm_v1'

if (!(Test-Path -LiteralPath $manifest)) {
    throw 'Prepare the official manifests first. See README.md.'
}

# A second launch should leave the original pipeline in charge.
$lockPath = Join-Path $data 'si447_lstm.lock'
$lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($ExistingExtractorPid -gt 0) {
        $extractor = Get-Process -Id $ExistingExtractorPid -ErrorAction SilentlyContinue
        if ($extractor) {
            Write-Output "Waiting for extraction process $ExistingExtractorPid"
            $extractor.WaitForExit()
        }
    }

    if (!(Test-Path -LiteralPath $features)) {
        $env:GLOG_minloglevel = '3'
        $env:OMP_NUM_THREADS = '1'
        $env:OPENBLAS_NUM_THREADS = '1'
        & $python -m ml.extract_si447_landmarks --manifest $manifest --output $features --workers $Workers
        if ($LASTEXITCODE -ne 0) {
            throw "MediaPipe extraction failed ($LASTEXITCODE). Completed batches were retained."
        }
    }

    Write-Output 'Training on 2,344 official train clips.'
    & $python -m ml.train_si447_lstm --features $features --output $artifact
    if ($LASTEXITCODE -ne 0) {
        throw "LSTM training failed ($LASTEXITCODE)."
    }
    $baseline = Join-Path $backend 'models\artifacts\viesign_full_motion\si447\metrics.json'
    if (Test-Path -LiteralPath $baseline) {
        $reference = (Get-Content -LiteralPath $baseline -Raw | ConvertFrom-Json).splits.test
        $result = (Get-Content -LiteralPath (Join-Path $artifact 'metrics.json') -Raw |
            ConvertFrom-Json).splits.test
        Write-Output ('SI447 test Top-1: {0:P2} (motion baseline {1:P2})' -f $result.top1, $reference.top1)
        Write-Output ('SI447 test macro-F1: {0:P2} (motion baseline {1:P2})' -f $result.macro_f1, $reference.macro_f1)
    }
    Write-Output "Completed SI447. Results: $artifact\metrics.json"
} finally {
    $lock.Dispose()
}
