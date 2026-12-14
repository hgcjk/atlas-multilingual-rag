# Atlas: draft evaluation questions from the ingested corpus (DeepSeek), for human review in Excel.
# Output: ..\evaluation\drafts\draft_<timestamp>.csv   Log: draft_log.txt
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "draft_log.txt") -Force | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Null
Set-Location (Join-Path $root "backend")
& (Join-Path $root "backend\.venv\Scripts\python.exe") -m scripts.draft_questions --per-doc 3 --parallel-items 5 --unanswerable 10 2>&1 | Out-Host
Write-Host ""
Write-Host "Drafts are in: $(Resolve-Path (Join-Path $root '..\evaluation\drafts'))"
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
