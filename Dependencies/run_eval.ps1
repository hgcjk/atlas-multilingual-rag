# Atlas: run the full evaluation on evaluation\datasets\atlas_v1.jsonl. Log: eval_log.txt
# Results: ..\evaluation\results\<timestamp>_v1\ (report.md, charts, per-case records)
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "eval_log.txt") -Force | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Null
Set-Location (Join-Path $root "backend")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
& $py -m scripts.run_eval --dataset ..\..\evaluation\datasets\atlas_v1.jsonl --modes retrieval,matrix,answers --label v1 2>&1 | Out-Host
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
