# Atlas: ingest the whole corpus/ folder into the "atlas-corpus" knowledge base (real cloud embeddings).
# Log: ingest_log.txt next to this script. Safe to re-run: identical files are skipped, cached
# embeddings are reused, failed files are retried.
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"   # print Python output live instead of at the end
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "ingest_log.txt") -Force | Out-Null
function Step($n) { Write-Host ""; Write-Host "===== $n =====" }
function Fail($m) { Write-Host "RESULT: FAILED - $m"; Stop-Transcript | Out-Null; Read-Host "Press Enter to close"; exit 1 }

$be = Join-Path $root "backend"
$env:PYTHONIOENCODING = "utf-8"
$env:UV_CACHE_DIR = "D:\agentcache\uv"
$py = Join-Path $be ".venv\Scripts\python.exe"

Step "1. Docker services"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "docker compose not healthy (is Docker Desktop running?)" }

Set-Location $be
Step "2. Migrations (adds embedding_cache)"
& $py -m alembic upgrade head 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "alembic upgrade failed" }
& $py -m scripts.init_qdrant 2>&1 | Out-Host

Step "3. Provider check"
& $py -m scripts.check_providers 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "providers not reachable" }

Step "4. Dry run"
& $py -m scripts.ingest_corpus --dry-run 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "dry run failed" }

Step "5. Ingest"
$t = Get-Date
& $py -m scripts.ingest_corpus --concurrency 2 2>&1 | Out-Host
$code = $LASTEXITCODE
Write-Host ("elapsed: {0:N0} s" -f ((Get-Date) - $t).TotalSeconds)
if ($code -ne 0) { Fail "some files failed (see above); re-run to retry them" }

Write-Host ""
Write-Host "RESULT: ALL CHECKS PASSED"
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
