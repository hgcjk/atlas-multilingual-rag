# Atlas: quick cross-lingual probe on the ingested corpus. Log: probe_log.txt
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"   # print Python output live instead of at the end
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "probe_log.txt") -Force | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Null
Set-Location (Join-Path $root "backend")
& (Join-Path $root "backend\.venv\Scripts\python.exe") -m scripts.probe_queries 2>&1 | Out-Host
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
