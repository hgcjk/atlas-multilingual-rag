# Atlas one-click environment setup + verification (Windows PowerShell)
# Writes everything to setup_log.txt next to this script.
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"   # print Python output live instead of at the end
# Show UTF-8 output from Python (Chinese / accented text) correctly in this console and log
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
$log = Join-Path $root "setup_log.txt"
Start-Transcript -Path $log -Force | Out-Null

function Step($name) { Write-Host ""; Write-Host "===== $name =====" }
function Fail($msg) { Write-Host "RESULT: FAILED - $msg"; Stop-Transcript | Out-Null; Read-Host "Press Enter to close"; exit 1 }

Set-Location $root
$env:UV_CACHE_DIR = "D:\agentcache\uv"
$env:UV_PYTHON_INSTALL_DIR = "D:\agentcache\python"

Step "0. Tools"
foreach ($t in @("docker", "uv")) {
    $c = Get-Command $t -ErrorAction SilentlyContinue
    if (-not $c) { Fail "$t not found on PATH" }
    Write-Host "$t -> $($c.Source)"
}
docker version --format "docker server {{.Server.Version}}"
if ($LASTEXITCODE -ne 0) { Fail "Docker engine not running - start Docker Desktop and rerun" }
uv --version

Step "1. Port check"
$pgPort = 5432
$busy = Get-NetTCPConnection -LocalPort 5432 -State Listen -ErrorAction SilentlyContinue
$ours = docker ps --filter "name=atlas-postgres" --format "{{.Names}}"
if ($busy -and -not $ours) {
    $pgPort = 5433
    Write-Host "Port 5432 already used by another program -> using 5433 for Atlas Postgres"
}
$env:POSTGRES_PORT = "$pgPort"
Set-Content -Path (Join-Path $root ".env") -Value "POSTGRES_PORT=$pgPort" -Encoding ascii

Step "2. docker compose up (Postgres + Qdrant)"
docker compose up -d --wait
if ($LASTEXITCODE -ne 0) { docker compose ps; docker compose logs --tail 40; Fail "docker compose did not become healthy" }
docker compose ps

Step "3. Python env (uv sync: core + dev + eval)"
Set-Location (Join-Path $root "backend")
uv sync --python 3.12 --extra dev --extra eval
if ($LASTEXITCODE -ne 0) { Fail "uv sync failed" }

$envFile = Join-Path (Get-Location) ".env"
if (-not (Test-Path $envFile)) { Copy-Item ".env.example" $envFile; Write-Host "created backend\.env from .env.example" }
$content = Get-Content $envFile -Raw
$content = $content -replace "localhost:\d+/atlas", "localhost:$pgPort/atlas"
Set-Content -Path $envFile -Value $content -Encoding utf8 -NoNewline
Select-String -Path $envFile -Pattern "DATABASE_URL|PROVIDER_MODE"

Step "4. alembic upgrade head"
uv run alembic upgrade head
if ($LASTEXITCODE -ne 0) { Fail "alembic upgrade failed" }

Step "5. init Qdrant collection"
uv run python -m scripts.init_qdrant
if ($LASTEXITCODE -ne 0) { Fail "init_qdrant failed" }

Step "6. ruff + pytest"
uv run ruff check .
if ($LASTEXITCODE -ne 0) { Fail "ruff failed" }
uv run pytest -q
if ($LASTEXITCODE -ne 0) { Fail "pytest failed" }

Step "7. uvicorn + GET /api/health"
$py = Join-Path (Get-Location) ".venv\Scripts\python.exe"
$proc = Start-Process -FilePath $py -ArgumentList "-m","uvicorn","app.main:app","--port","8000" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 3
        Write-Host "HTTP $($r.StatusCode)"; Write-Host $r.Content
        if ($r.StatusCode -eq 200) { $ok = $true }
        break
    } catch {
        if ($_.Exception.Response) { Write-Host "HTTP error: $($_.Exception.Message)"; break }
    }
}
Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
if (-not $ok) { Fail "/api/health did not return 200" }

Write-Host ""
Write-Host "RESULT: ALL CHECKS PASSED"
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
