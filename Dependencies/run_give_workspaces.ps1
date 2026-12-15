# Atlas: give the script-built knowledge bases (owned by dev@local) to your web account.
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Null
$email = Read-Host "Email of the account you registered in the web UI"
Set-Location (Join-Path $root "backend")
& (Join-Path $root "backend\.venv\Scripts\python.exe") -m scripts.give_workspaces --to $email 2>&1 | Out-Host
Read-Host "Press Enter to close"
