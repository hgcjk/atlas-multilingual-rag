# Atlas: fill missing cross-language evidence in the newest draft and add review hints.
# Output: ..\evaluation\drafts\draft_<ts>_realigned.csv   Log: realign_log.txt
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "realign_log.txt") -Force | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Null
Set-Location (Join-Path $root "backend")
& (Join-Path $root "backend\.venv\Scripts\python.exe") -m scripts.realign_drafts 2>&1 | Out-Host
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
