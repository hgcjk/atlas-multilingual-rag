# Atlas experiment: contextual chunk headers.
# 1) index the corpus again into "atlas-corpus-ctx" with [Document: <title>] headers
# 2) evaluate A_dense_only, D_hybrid_translate, E_full (retrieval + 3x3 matrix) on it
# The baseline (no headers) is the v2 run on "atlas-corpus". Log: ctx_log.txt
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "ctx_log.txt") -Force | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Null
Set-Location (Join-Path $root "backend")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
Write-Host "===== migrations ====="
& $py -m alembic upgrade head 2>&1 | Out-Host
Write-Host "===== ingest atlas-corpus-ctx (with contextual headers) ====="
& $py -m scripts.ingest_corpus --workspace-name atlas-corpus-ctx --contextual-headers --concurrency 2 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Write-Host "RESULT: FAILED - ingestion"; Stop-Transcript | Out-Null; Read-Host "Press Enter to close"; exit 1 }
Write-Host "===== evaluate ====="
& $py -m scripts.run_eval --dataset ..\..\evaluation\datasets\atlas_v1.jsonl --workspace-name atlas-corpus-ctx --modes retrieval,matrix --experiments A_dense_only,D_hybrid_translate,E_full --label v2-ctx 2>&1 | Out-Host
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
