# Rebuilds dist\KalshiBot.exe. Run from this folder:  powershell -ExecutionPolicy Bypass -File build.ps1
# Uses a venv at C:\venvs\kalshi (short path: avoids a Windows long-path DLL error with cryptography).
$venv = "C:\venvs\kalshi"
if (-not (Test-Path "$venv\Scripts\python.exe")) { python -m venv $venv }
& "$venv\Scripts\python.exe" -m pip install -q -r requirements.txt pyinstaller
& "$venv\Scripts\pyinstaller.exe" --onefile --windowed --name KalshiBot --noconfirm --clean --add-data "kalshi_bot/web;kalshi_bot/web" `
    --workpath "$env:TEMP\kalshibot-build" --specpath "$env:TEMP\kalshibot-build" --distpath dist launcher.py
Write-Host "Built dist\KalshiBot.exe"
