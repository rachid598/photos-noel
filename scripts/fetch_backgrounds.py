#!/usr/bin/env python3
"""Télécharge les fonds photographiques de Noël listés dans
photostudio/resources/backgrounds/CREDITS.json (Wikimedia Commons, licences
CC BY / CC BY-SA) et les réduit à 2 400 px. Les crédits sont affichés dans
l'application (Aide → À propos) et dans THIRD_PARTY_NOTICES.md."""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "testbank"))
from build_testbank import _get  # noqa: E402  (téléchargement respectueux des limites)

DIR = ROOT / "photostudio" / "resources" / "backgrounds"


def main() -> int:
    credits = json.loads((DIR / "CREDITS.json").read_text(encoding="utf-8"))["fonds"]
    for c in credits:
        dest = DIR / c["fichier"]
        if dest.exists():
            print("[ok]", dest.name)
            continue
        q = urllib.parse.urlencode({"action": "query", "titles": c["titre"], "prop": "imageinfo",
                                    "iiprop": "url", "iiurlwidth": 2400, "format": "json"})
        info = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + q))
        ii = next(iter(info["query"]["pages"].values()))["imageinfo"][0]
        url = (ii.get("thumburl") or ii["url"]).replace("thumb.wikimedia.org", "upload.wikimedia.org").split("?")[0]
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(_get(url)))).convert("RGB")
        im.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
        im.save(dest, "JPEG", quality=88)
        print("[téléchargé]", dest.name, im.size)
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
