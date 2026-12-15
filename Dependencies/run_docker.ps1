# Atlas: build and start the whole app in Docker (Postgres + Qdrant + API + web UI), then open it.
# Log: docker_log.txt. Stop with run_docker_stop.bat (data volumes are kept).
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "docker_log.txt") -Force | Out-Null
Set-Location $root

function Test-Port([int]$p) {
    try {
        $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Any, $p)
        $l.Start(); $l.Stop(); return $true
    } catch { return $false }
}
function Get-FreePort([int[]]$candidates) {
    foreach ($p in $candidates) { if (Test-Port $p) { return $p } }
    return $null
}
function Done([string]$msg) { Write-Host $msg; Stop-Transcript | Out-Null; Read-Host "Press Enter to close"; exit }

if (-not (Test-Path "backend\assets\bge-m3\tokenizer.json")) { Done "RESULT: FAILED - run run_integration.bat once first (downloads the tokenizer)" }

# The DeepSeek key is often a Windows user variable; make sure this session sees it.
if (-not $env:DEEPSEEK_API_KEY) { $env:DEEPSEEK_API_KEY = [Environment]::GetEnvironmentVariable("DEEPSEEK_API_KEY", "User") }
$hasKeyInEnvFile = Select-String -Path "backend\.env" -Pattern '^\s*LLM_API_KEY\s*=\s*\S' -Quiet
if (-not $env:DEEPSEEK_API_KEY -and -not $hasKeyInEnvFile) { Write-Host "WARNING: no DeepSeek key found (DEEPSEEK_API_KEY / LLM_API_KEY); answers will fail." }

# Ports already held by this stack's own containers count as free (re-running the script).
$running = docker compose --profile full ps --services --status running 2>$null
$env:WEB_PORT = if ($running -contains "web") { (docker compose --profile full port web 80) -replace '.*:', '' } else { Get-FreePort 8080, 8090, 8888, 3000 }
$env:API_PORT = if ($running -contains "api") { (docker compose --profile full port api 8000) -replace '.*:', '' } else { Get-FreePort 8001, 8011, 8101 }
if (-not $env:WEB_PORT -or -not $env:API_PORT) { Done "RESULT: FAILED - no free port for the web UI or the API" }

Write-Host "===== build + start (the first build takes a few minutes) ====="
docker compose --profile full up -d --build --wait
docker compose --profile full ps

$url = "http://localhost:$($env:WEB_PORT)"
Write-Host "===== GET $url/api/health (through Nginx) ====="
try {
    $r = Invoke-WebRequest -Uri "$url/api/health" -UseBasicParsing -TimeoutSec 10
    Write-Host "HTTP $($r.StatusCode)"; Write-Host $r.Content
    Start-Process $url
    Done "RESULT: Atlas is running at $url   (API docs: http://localhost:$($env:API_PORT)/api/docs)"
} catch {
    docker compose --profile full logs --tail 40 api web
    Done "RESULT: FAILED - $($_.Exception.Message)"
}
