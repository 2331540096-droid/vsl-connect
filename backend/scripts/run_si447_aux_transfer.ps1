param([int]$ExistingExtractorPid = 0, [int]$Workers = 6, [ValidateSet(16, 32)][int]$Frames = 16)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = '.\.venv\Scripts\python.exe'
$data = 'data/processed/viesign_full'
$archive = 'data/raw/viesign10k/VieSign10K.zip'
$suffix = if ($Frames -eq 32) { '_32' } else { '' }
$official = "$data/si447_landmarks${suffix}.npz"
$aux = "$data/si447_aux_train_landmarks${suffix}.npz"
$baseline = 'models/artifacts/si447_signbert_hands17/metrics.json'
$output = if ($Frames -eq 32) {
    'models/artifacts/si447_transformers_32_frames'
} else {
    'models/artifacts/si447_aux_transformer_v1'
}

if (!(Test-Path "$data/si447.csv") -or !(Test-Path $baseline)) {
    throw 'Prepare the SI447 manifest and scratch Transformer reference first.'
}

$lock = [System.IO.File]::Open(
    (Join-Path (Get-Location) "$data/si447_aux_transfer${suffix}.lock"),
    'OpenOrCreate', 'ReadWrite', 'None'
)
try {
    if ($ExistingExtractorPid -gt 0) {
        $extractor = Get-Process -Id $ExistingExtractorPid -ErrorAction SilentlyContinue
        if ($extractor) {
            Write-Output "Waiting for landmark extractor $ExistingExtractorPid"
            $extractor.WaitForExit()
        }
    }
    $env:GLOG_minloglevel = '3'
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    if (!(Test-Path $official)) {
        & $python -m ml.extract_si447_landmarks --workers $Workers --frames $Frames `
            --manifest "$data/si447.csv" --output $official
        if ($LASTEXITCODE) { throw "Official landmark extraction failed ($LASTEXITCODE)." }
    }
    if (!(Test-Path $aux)) {
        & $python -m ml.prepare_si447_aux --data $data --archive $archive
        if ($LASTEXITCODE) { throw "Auxiliary manifest failed ($LASTEXITCODE)." }
        & $python -m ml.extract_si447_landmarks --auxiliary-train --workers $Workers --frames $Frames `
            --manifest "$data/si447_aux_train.csv" --output $aux
        if ($LASTEXITCODE) { throw "Auxiliary landmark extraction failed ($LASTEXITCODE)." }
    }
    $comparison = @()
    if ($Frames -eq 32) {
        $comparison = @('--ensemble-reference', 'models/artifacts/si447_transformer_ensemble/metrics.json')
    }
    & $python -m ml.train_si447_aux_transfer --features $official --frames $Frames `
        --aux-features $aux --audit "$data/si447_aux_audit.json" --baseline $baseline `
        --output $output @comparison
    if ($LASTEXITCODE) { throw "Transformer training failed ($LASTEXITCODE)." }
    Write-Output "Completed. Results: $output/metrics.json"
} finally {
    $lock.Dispose()
}
