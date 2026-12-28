# Ustawia srodowisko projektu w biezacym oknie PowerShell. Uruchom z kropka:
#     . .\env.ps1
# Potem dzialaja zwykle komendy: uv sync, uv run isaaclab ..., uv add ...
#
# Venv lezy poza OneDrive, bo synchronizacja kilku GB drobnych plikow psuje instalacje.
$env:UV_PROJECT_ENVIRONMENT = Join-Path $env:USERPROFILE '.venvs\isaac_tasks'
$env:UV_HTTP_TIMEOUT = '600'
Set-Location $PSScriptRoot
Write-Host "isaac_tasks: venv = $env:UV_PROJECT_ENVIRONMENT"
