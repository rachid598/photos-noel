# Environnement de développement (Windows PowerShell)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts\fetch_models.py
python scripts\make_icons.py
Write-Host "Prêt. Lancer l'application : python -m photostudio ; tests : pytest"
