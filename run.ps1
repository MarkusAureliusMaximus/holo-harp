Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Missing .venv. From this folder run: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install --no-deps -r requirements.txt"
}
& $python -m src.main @args
exit $LASTEXITCODE
