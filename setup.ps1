# Day 1 setup: venv + Relevan SDK. Run from this folder.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "1/3 Creating virtual environment (.venv)..."
if (-not (Test-Path ".venv")) { py -3.11 -m venv .venv }

Write-Host "2/3 Installing Relevan SDK..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "3/3 Checking SDK and key..."
& .\.venv\Scripts\python.exe -c "import relevan; print('relevan SDK version:', relevan.__version__)"
if ($env:RELEVAN_API_KEY) { Write-Host "RELEVAN_API_KEY is set in this window" }
else { Write-Host "RELEVAN_API_KEY is MISSING in this window. Set it, then run the probe." }

Write-Host ""
Write-Host "Setup done. Next run:  .\.venv\Scripts\python.exe probe_search.py"
