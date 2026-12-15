# Atlas: start Postgres + Qdrant and the API on http://127.0.0.1:8000 (keep this window open).
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Set-Location $root
Write-Host "Starting Postgres and Qdrant..."
docker compose up -d --wait 2>&1 | Out-Host
Set-Location (Join-Path $root "backend")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
& $py -m alembic upgrade head 2>&1 | Out-Host
Write-Host "API: http://127.0.0.1:8000/api/docs   (Ctrl+C to stop)"
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload 2>&1 | Out-Host
Read-Host "Press Enter to close"
