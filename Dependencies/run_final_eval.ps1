# Atlas: final evaluation with the current default settings, then grading of the answers.
# Paid API calls (about CNY 3-6). Knowledge base: atlas-corpus-ctx (contextual headers). Log: eval_log.txt
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root "eval_log.txt") -Force | Out-Null

function Stop-Run([string]$Message) {
    Write-Host $Message
    Stop-Transcript | Out-Null
    Read-Host "Press Enter to close"
    exit 1
}

Set-Location $root
docker compose up -d --wait 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Stop-Run "RESULT: FAILED - start Docker Desktop first, then run this again. Nothing was spent." }
Set-Location (Join-Path $root "backend")
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
& $py -m alembic upgrade head 2>&1 | Out-Null

Write-Host "===== 1/4 check the API keys (a few tiny calls) ====="
& $py -m scripts.check_providers 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Stop-Run "RESULT: FAILED - a provider check failed, see above. The evaluation was not started." }
& $py -m scripts.judge_answers --check 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Stop-Run "RESULT: FAILED - the judge model is not reachable, see above. The evaluation was not started." }

Write-Host "===== 2/4 trial run on 3 cases ====="
$trial = Join-Path $root "backend\data\eval_trial"
& $py -m scripts.run_eval --workspace-name atlas-corpus-ctx --modes answers --limit 3 --fail-on-degraded --label trial --results-dir $trial 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Stop-Run "RESULT: FAILED - the trial run failed, see above. The full evaluation was not started." }

Write-Host "===== 3/4 full evaluation (10-30 minutes) ====="
& $py -m scripts.run_eval --workspace-name atlas-corpus-ctx --modes retrieval,matrix,answers --fail-on-degraded --label v3-default 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Stop-Run "RESULT: FAILED - some calls failed during the evaluation, see the WARNING above. Do not use these numbers." }

Write-Host "===== 4/4 grade the answers ====="
& $py -m scripts.judge_answers --run latest 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Stop-Run "RESULT: FAILED - grading. The evaluation is saved; only this step has to be repeated." }

Stop-Transcript | Out-Null
Write-Host "RESULT: DONE"
Read-Host "Press Enter to close"
