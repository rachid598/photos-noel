#!/usr/bin/env python3
"""Génère les icônes de l'application (PNG, ICO Windows, ICNS macOS) à partir
d'un dessin vectoriel simple (aucune ressource externe)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def draw(size: int) -> Image.Image:
    s = size
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(s * 0.22)
    d.rounded_rectangle([int(s * 0.03), int(s * 0.03), int(s * 0.97), int(s * 0.97)], r, fill=(59, 130, 246, 255))
    cx = s / 2
    d.ellipse([cx - s * 0.16, s * 0.23, cx + s * 0.16, s * 0.55], fill="white")
    d.pieslice([s * 0.2, s * 0.58, s * 0.8, s * 1.18], 180, 360, fill="white")
    d.ellipse([s * 0.70, s * 0.14, s * 0.84, s * 0.28], fill=(253, 224, 71, 255))
    return im


def main():
    out = ROOT / "packaging"
    res = ROOT / "photostudio" / "resources" / "icons"
    res.mkdir(parents=True, exist_ok=True)
    big = draw(1024)
    big.resize((256, 256), Image.Resampling.LANCZOS).save(res / "app.png")
    big.save(out / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    try:
        big.save(out / "icon.icns")
    except Exception as exc:  # Pillow sans support ICNS : ignoré
        print("ICNS non généré :", exc)
    print("Icônes générées.")


if __name__ == "__main__":
    main()
