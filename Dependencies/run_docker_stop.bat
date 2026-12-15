@echo off
rem Stop the Docker stack started by run_docker.bat. Data (accounts, documents, vectors) is kept.
cd /d "%~dp0"
docker compose --profile full down
pause
