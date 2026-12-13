$ErrorActionPreference = 'Stop'

$request = '{"jsonrpc":"2.0","id":"vsl-download-status","method":"aria2.tellActive","params":["token:vsl-local-download",["gid","totalLength","completedLength","downloadSpeed","files"]]}'

try {
    $response = Invoke-RestMethod `
        -Method Post `
        -Uri 'http://127.0.0.1:6800/jsonrpc' `
        -ContentType 'application/json' `
        -Body $request
} catch {
    Write-Host 'Trinh tai khong chay hoac cong theo doi 6800 chua san sang.' -ForegroundColor Yellow
    Write-Host $_.Exception.Message -ForegroundColor DarkGray
    exit 1
}

$item = @($response.result)[0]
if (-not $item) {
    Write-Host 'Khong co file nao dang duoc tai.' -ForegroundColor Yellow
    exit 0
}

$total = [double]$item.totalLength
$completed = [double]$item.completedLength
$speed = [double]$item.downloadSpeed
$percent = if ($total -gt 0) { 100 * $completed / $total } else { 0 }
$remainingSeconds = if ($speed -gt 0) { ($total - $completed) / $speed } else { 0 }
$eta = if ($speed -gt 0) { [TimeSpan]::FromSeconds($remainingSeconds) } else { $null }
$filePath = if ($item.files.Count -gt 0) { $item.files[0].path } else { '' }

[pscustomobject]@{
    Percent = '{0:N2}%' -f $percent
    Downloaded = '{0:N2} GB' -f ($completed / 1GB)
    Total = '{0:N2} GB' -f ($total / 1GB)
    Speed = '{0:N2} MB/s' -f ($speed / 1MB)
    ETA = if ($eta) { $eta.ToString('hh\:mm\:ss') } else { 'Dang tinh...' }
    File = $filePath
} | Format-List

