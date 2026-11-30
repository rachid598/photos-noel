#!/usr/bin/env bash
# Environnement de développement (Linux / macOS)
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts/fetch_models.py
python scripts/make_icons.py
echo "Prêt. Lancer l'application : python -m photostudio ; tests : pytest"
