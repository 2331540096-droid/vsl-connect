$ErrorActionPreference = 'Stop'

if (Test-NetConnection -ComputerName 127.0.0.1 -Port 6800 -InformationLevel Quiet) {
    Write-Host 'Trinh tai dang chay. Dung scripts\download_status.ps1 de xem tien do.'
    exit 0
}

$wingetRoot = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
$aria2 = Get-ChildItem -LiteralPath $wingetRoot -Filter aria2c.exe -Recurse -File |
    Select-Object -First 1 -ExpandProperty FullName

if (-not $aria2) {
    throw 'Khong tim thay aria2c. Cai bang: winget install --id aria2.aria2 --exact'
}

$downloadDir = Join-Path (Split-Path -Parent $PSScriptRoot) 'backend\data\raw\viesign10k'
$arguments = @(
    '--continue=true'
    '--enable-rpc=true'
    '--rpc-listen-all=false'
    '--rpc-listen-port=6800'
    '--rpc-secret=vsl-local-download'
    ('--dir="{0}"' -f $downloadDir)
    '--out=VieSign10K.zip.part'
    '--split=16'
    '--max-connection-per-server=16'
    '--min-split-size=16M'
    '--file-allocation=none'
    '--max-tries=0'
    '--retry-wait=5'
    ('--log="{0}\download.log"' -f $downloadDir)
    '--log-level=notice'
    'https://zenodo.org/api/records/23610105/files/VieSign10K.zip/content'
)

$process = Start-Process `
    -FilePath $aria2 `
    -ArgumentList $arguments `
    -WindowStyle Hidden `
    -PassThru

Start-Sleep -Seconds 3
if ($process.HasExited) {
    throw "aria2 da dung voi exit code $($process.ExitCode). Xem $downloadDir\download.log"
}

Write-Host "Da chay tai nen. Process ID: $($process.Id)"
Write-Host 'Xem tien do: .\scripts\download_status.ps1'

