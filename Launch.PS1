Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (!(Test-Path $python)) {
    Write-Host "ERROR: Virtual environment not found!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

& $python chat.py -i -n 300 -t 0.9

Read-Host "Press Enter to exit"
