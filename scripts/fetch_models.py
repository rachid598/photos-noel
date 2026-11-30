#!/usr/bin/env python3
"""Télécharge les modèles ONNX autorisés AVANT la compilation (jamais à l'exécution).

    python scripts/fetch_models.py            # télécharge dans ./models
    python scripts/fetch_models.py --check    # vérifie seulement les sommes SHA-256

Chaque fichier est vérifié par SHA-256 ; un fichier différent est refusé.
Licences : MODNet (Apache-2.0), YuNet (MIT) — voir THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photostudio.matting.models import MODELS  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "models"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    ok = True
    for info in MODELS.values():
        target = dest / info.filename
        if target.exists() and sha256(target) == info.sha256:
            print(f"[ok] {info.filename} ({info.license})")
            continue
        if args.check:
            print(f"[manquant] {info.filename}")
            ok = False
            continue
        print(f"[téléchargement] {info.filename} depuis {info.url}")
        with tempfile.NamedTemporaryFile(delete=False, dir=dest, suffix=".part") as tmp:
            req = urllib.request.Request(info.url, headers={"User-Agent": "photostudio-ecole-build"})
            with urllib.request.urlopen(req, timeout=120) as r:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    tmp.write(chunk)
        tmp_path = Path(tmp.name)
        digest = sha256(tmp_path)
        if digest != info.sha256:
            tmp_path.unlink(missing_ok=True)
            print(f"[ERREUR] somme de contrôle inattendue pour {info.filename} : {digest}")
            ok = False
            continue
        tmp_path.replace(target)
        print(f"[ok] {info.filename} vérifié")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
