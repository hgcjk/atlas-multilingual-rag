# Atlas: start Postgres + Qdrant and the API (keep this window open).
# Picks the first free port of 8000/8010/8080/8800 and writes it to frontend\.api-port for Vite.
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = $PSScriptRoot
Set-Location $root

function Test-Port([int]$p) {
    try {
        $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse("127.0.0.1"), $p)
        $l.Start(); $l.Stop(); return $true
    } catch { return $false }
}

$port = $null
foreach ($p in 8000, 8010, 8080, 8800) {
    if (Test-Port $p) { $port = $p; break }
    $owner = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($owner) {
        $proc = Get-Process -Id $owner.OwningProcess -ErrorAction SilentlyContinue
        Write-Host "Port $p is used by: $($proc.ProcessName) (PID $($owner.OwningProcess))"
    } else {
        Write-Host "Port $p is reserved by Windows (excluded port range)"
    }
}
if (-not $port) { Write-Host "No free port found."; Read-Host "Press Enter to close"; exit 1 }
Set-Content -Path (Join-Path $root "frontend\.api-port") -Value $port -NoNewline -Encoding ascii

Write-Host "Starting Postgres and Qdrant..."
docker compose up -d --wait
Set-Location (Join-Path $root "backend")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
& $py -m alembic upgrade head
Write-Host ""
Write-Host "API: http://127.0.0.1:$port/api/docs   (Ctrl+C to stop)"
& $py -m uvicorn app.main:app --host 127.0.0.1 --port $port --reload
Read-Host "Press Enter to close"
