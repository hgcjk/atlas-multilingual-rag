# Atlas: build and start the full stack in Docker (Postgres + Qdrant + API) and check /api/health.
# Log: docker_log.txt. Stop with: docker compose --profile full down   (data volumes are kept)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "docker_log.txt") -Force | Out-Null
Set-Location $root
if (-not (Test-Path "backend\assets\bge-m3\tokenizer.json")) { Write-Host "RESULT: FAILED - run run_integration.bat once first (downloads the tokenizer)"; Stop-Transcript | Out-Null; Read-Host "Press Enter"; exit 1 }
Write-Host "===== build + start (first build takes a few minutes) ====="
docker compose --profile full up -d --build --wait 2>&1 | Out-Host
docker compose --profile full ps 2>&1 | Out-Host
Write-Host "===== GET /api/health ====="
try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 10
    Write-Host "HTTP $($r.StatusCode)"; Write-Host $r.Content
    if ($r.StatusCode -eq 200) { Write-Host "RESULT: ALL CHECKS PASSED (API in Docker at http://localhost:8000/api/docs)" }
} catch {
    Write-Host "RESULT: FAILED - $($_.Exception.Message)"
    docker compose --profile full logs --tail 60 api 2>&1 | Out-Host
}
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
