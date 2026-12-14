# Atlas integration run (Windows): tokenizer download, migrations, Qdrant layout, live E2E smoke test.
# Log: integration_log.txt next to this script.
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"   # print Python output live instead of at the end
# Show UTF-8 output from Python (Chinese / accented text) correctly in this console and log
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "integration_log.txt") -Force | Out-Null
function Step($n) { Write-Host ""; Write-Host "===== $n =====" }
function Fail($m) { Write-Host "RESULT: FAILED - $m"; Stop-Transcript | Out-Null; Read-Host "Press Enter to close"; exit 1 }

$be = Join-Path $root "backend"
Set-Location $be
$env:UV_CACHE_DIR = "D:\agentcache\uv"
$env:UV_PYTHON_INSTALL_DIR = "D:\agentcache\python"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $be ".venv\Scripts\python.exe"

Step "1. Docker services"
Set-Location $root
docker compose up -d --wait 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "docker compose not healthy (is Docker Desktop running?)" }
Set-Location $be

Step "2. BGE-M3 tokenizer.json"
$tok = Join-Path $be "assets\bge-m3\tokenizer.json"
if (-not (Test-Path $tok)) {
    New-Item -ItemType Directory -Force -Path (Split-Path $tok) | Out-Null
    Write-Host "downloading from huggingface.co/BAAI/bge-m3 ..."
    try {
        Invoke-WebRequest -Uri "https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer.json" -OutFile $tok -UseBasicParsing -TimeoutSec 300
    } catch { Remove-Item $tok -ErrorAction SilentlyContinue; Fail "tokenizer download failed: $($_.Exception.Message)" }
}
Write-Host ("tokenizer.json size: {0:N1} MB" -f ((Get-Item $tok).Length / 1MB))
& $py -c "from app.ingestion.tokenizer import load_tokenizer as L; t=L(); print('vocab', t.get_vocab_size(), 'tokens:', t.encode('Reglement des etudes / resit rules', add_special_tokens=False).tokens)"
if ($LASTEXITCODE -ne 0) { Fail "tokenizer does not load" }

Step "3. uv sync (picks up new dependencies)"
uv sync --python 3.12 --extra dev --extra eval 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "uv sync failed" }

Step "4. alembic upgrade head"
& $py -m alembic upgrade head 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "alembic upgrade failed" }
& $py -m alembic current 2>&1 | Out-Host

Step "5. Qdrant collection layout"
& $py -m scripts.init_qdrant 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "init_qdrant failed" }

Step "6. ruff + pytest"
& $py -m ruff check . 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "ruff failed" }
& $py -m pytest -q -p no:cacheprovider 2>&1 | Select-Object -Last 3 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "pytest failed" }

Step "7. Live E2E (uvicorn + real Postgres/Qdrant)"
$out = Join-Path $be "data\uvicorn_e2e.log"
New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null
$proc = Start-Process -FilePath $py -ArgumentList "-m","uvicorn","app.main:app","--port","8000" -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
$up = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try { Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true; break } catch {}
}
if (-not $up) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue; Get-Content "$out.err" -Tail 30 | Out-Host; Fail "uvicorn did not start" }
& $py -m scripts.e2e_smoke 2>&1 | Out-Host
$e2e = $LASTEXITCODE
Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
if ($e2e -ne 0) { Write-Host "--- uvicorn stderr (last 40 lines)"; Get-Content "$out.err" -Tail 40 | Out-Host; Fail "E2E smoke test failed" }

Write-Host ""
Write-Host "RESULT: ALL CHECKS PASSED"
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
