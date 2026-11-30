"""Photos de démonstration embarquées (portraits sous licence libre)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .utils.paths import resource_path, user_data_dir


def demo_source_dir() -> Path:
    return resource_path("demo")


def demo_credits() -> list[dict]:
    f = demo_source_dir() / "CREDITS.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))["photos"]
    except Exception:
        return []


def install_demo_photos() -> Path:
    """Copie les photos de démonstration dans le dossier de données de
    l'utilisateur (les ressources de l'application ne sont jamais modifiées)."""
    src = demo_source_dir()
    files = sorted(p for p in src.glob("*.jpg"))
    if not files:
        raise FileNotFoundError("aucune photo de démonstration n'est installée")
    dest = user_data_dir() / "demonstration"
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        target = dest / f.name
        if not target.exists():
            shutil.copy2(f, target)
    shutil.copy2(src / "CREDITS.json", dest / "CREDITS.json")
    return dest
