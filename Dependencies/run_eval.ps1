# Atlas: run the full evaluation. Log: eval_log.txt
# Usage: run_eval.bat [workspace] [label] [modes] [experiments]   (defaults: atlas-corpus v2 retrieval,matrix,answers all)
# Results: ..\evaluation\results\<timestamp>_<label>\ (report.md, charts, per-case records)
param([string]$Workspace = "atlas-corpus", [string]$Label = "v2", [string]$Modes = "retrieval,matrix,answers", [string]$Experiments = "")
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
& $py -m alembic upgrade head 2>&1 | Out-Null
$expArgs = @(); if ($Experiments) { $expArgs = @("--experiments", $Experiments) }
& $py -m scripts.run_eval --dataset ..\..\evaluation\datasets\atlas_v1.jsonl --workspace-name $Workspace --modes $Modes --label $Label @expArgs 2>&1 | Out-Host
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
