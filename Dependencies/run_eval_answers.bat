@echo off
rem Re-run only the answer/refusal evaluation on atlas-corpus (the v2 answer run hit an empty balance).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_eval.ps1" -Workspace atlas-corpus -Label v2-answers -Modes answers
