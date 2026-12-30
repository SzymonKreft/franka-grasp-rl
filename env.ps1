# Sets up the project environment in the current PowerShell window. Run with a dot:
#     . .\env.ps1
# Then the usual commands work: uv sync, uv run isaaclab ..., uv add ...
#
# The venv lives outside OneDrive, because syncing gigabytes of small files breaks it.
$env:UV_PROJECT_ENVIRONMENT = Join-Path $env:USERPROFILE '.venvs\isaac_tasks'
$env:UV_HTTP_TIMEOUT = '600'
Set-Location $PSScriptRoot
Write-Host "isaac_tasks: venv = $env:UV_PROJECT_ENVIRONMENT"
