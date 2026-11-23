param(
    [string]$Server = '107-ustc',
    [string]$RemoteProject = 'dl/final_lab/gesture_mouse'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($RemoteProject -notmatch '^[a-zA-Z0-9_./-]+$') { throw 'Use a simple relative remote path.' }
New-Item -ItemType Directory -Force -Path 'runs' | Out-Null
$remoteCommand = "cd ~/$RemoteProject && test -f runs/gesture_mouse/selection.json && test -f runs/gesture_mouse/yolo11n_416_test/metrics.json && test -f runs/gesture_mouse/yolo11n_320_test/metrics.json && tar -czf runs/results-transfer.tar.gz runs/gesture_mouse logs"
& ssh $Server $remoteCommand
if ($LASTEXITCODE -ne 0) { throw 'Remote evaluation is incomplete or result packaging failed.' }
& scp "${Server}:${RemoteProject}/runs/results-transfer.tar.gz" 'runs/results-transfer.tar.gz'
if ($LASTEXITCODE -ne 0) { throw 'Result download failed.' }
& tar -xzf 'runs/results-transfer.tar.gz'
if ($LASTEXITCODE -ne 0) { throw 'Result extraction failed.' }
$selection = Get-Content -Raw 'runs/gesture_mouse/selection.json' | ConvertFrom-Json
Copy-Item -LiteralPath "runs/gesture_mouse/$($selection.selected.name)/weights/best.pt" -Destination 'best.pt'
Copy-Item -LiteralPath 'runs/gesture_mouse/yolo11n_320/weights/best.pt' -Destination 'best_320.pt'
Copy-Item -LiteralPath 'runs/gesture_mouse/yolo11n_416/weights/best.pt' -Destination 'best_416.pt'
Write-Output "Downloaded both experiments. Selected input size: $($selection.selected.imgsz)"
