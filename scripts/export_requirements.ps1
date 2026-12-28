# Generuje requirements.txt z uv.lock (z indeksami NVIDII i PyTorcha, ktorych uv export nie zapisuje).
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\env.ps1')
$body = uv export --quiet --locked --no-dev --no-hashes --no-emit-project --no-header
if ($LASTEXITCODE -ne 0) { throw 'uv export nie powiodl sie (uruchom: uv lock)' }
$header = @(
    '# Wygenerowane przez scripts/export_requirements.ps1 - nie edytuj recznie.'
    '--extra-index-url https://pypi.nvidia.com'
    '--extra-index-url https://download.pytorch.org/whl/cu130'
)
$text = (($header + $body) -join "`n") + "`n"
[IO.File]::WriteAllText((Join-Path (Get-Location) 'requirements.txt'), $text)
