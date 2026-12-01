#!/usr/bin/env python3
"""Planche avant / après pour chaque type de dégradation de la banque de test :
variante dégradée → correction PhotoStudio (style « Correction automatique
uniquement », fond d'origine) → référence. Fond vert : sujet remplacé sur fond
studio. Utilise uniquement la banque redistribuable (testbank/)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from planches_presets import grid, render, tile  # noqa: E402

from photostudio.testing.degrade import DEGRADATIONS  # noqa: E402


def main() -> int:
    bank = ROOT / "testbank"
    man = json.loads((bank / "MANIFEST.json").read_text(encoding="utf-8"))["images"]
    refs = {i["reference"]: bank / i["fichier"] for i in man if i["degradation"] is None}
    out = ROOT / "docs" / "rapport"
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="planches-deg-"))
    tiles = []
    for kind, label in DEGRADATIONS.items():
        it = next(i for i in man if i["degradation"] == kind)
        deg = bank / it["fichier"]
        bg = "studio-gris" if kind == "fond_vert_irregulier" else "original"
        corr = render(deg, "auto", bg, ("original", "original"), work=work)
        tiles += [tile(np.asarray(Image.open(deg).convert("RGB")), label.split(" (")[0]),
                  tile(corr, "Correction PhotoStudio"),
                  tile(np.asarray(Image.open(refs[it["reference"]]).convert("RGB")), "Référence")]
        print("[ok]", kind, flush=True)
    grid(tiles, 3, "Avant / après par type de dégradation (banque de test, style « Correction automatique »)").save(
        out / "avant_apres_degradations.jpg", quality=84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
