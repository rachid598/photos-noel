#!/usr/bin/env python3
"""Planches comparatives avant/après pour chaque style (preset).

    python scripts/planches_presets.py --images testbank/references/*/*.jpg --out docs/rapport

Produit :
  - presets_<image>.jpg : original + les 10 styles intégrés (fond d'origine) ;
  - fonds_<image>.jpg   : original + 6 fonds (détourage automatique, style classique) ;
  - avant_apres_<dégradation>.jpg : variante dégradée / correction / référence.
Chaque vignette est légendée. Seules des images redistribuables doivent être
utilisées pour les planches publiées.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TILE = 300


def font(size=15):
    for n in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(n, size)
        except Exception:
            pass
    return ImageFont.load_default()


def tile(img8: np.ndarray, label: str) -> Image.Image:
    im = Image.fromarray(img8)
    im.thumbnail((TILE, TILE), Image.Resampling.LANCZOS)
    t = Image.new("RGB", (TILE, TILE + 26), "white")
    t.paste(im, ((TILE - im.width) // 2, (TILE - im.height) // 2))
    d = ImageDraw.Draw(t)
    f = font(14)
    lab = label if d.textlength(label, font=f) < TILE - 6 else label[:34] + "…"
    d.text(((TILE - d.textlength(lab, font=f)) / 2, TILE + 4), lab, fill=(30, 30, 30), font=f)
    return t


def grid(tiles: list[Image.Image], cols: int, title: str) -> Image.Image:
    rows = (len(tiles) + cols - 1) // cols
    head = 40
    g = Image.new("RGB", (cols * TILE + (cols + 1) * 6, rows * (TILE + 32) + head), (245, 245, 245))
    d = ImageDraw.Draw(g)
    d.text((10, 10), title, fill=(20, 20, 20), font=font(18))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        g.paste(t, (6 + c * (TILE + 6), head + r * (TILE + 32)))
    return g


def render(img_path: Path, preset_id: str, background: str, crop=("original", "original"), work: Path | None = None):
    from photostudio.export.exporter import to_uint8
    from photostudio.presets.builtin import PresetManager
    from photostudio.presets.model import PresetParams
    from photostudio.render import RenderSettings, prepare, render as rnd

    work = work or Path(tempfile.mkdtemp(prefix="planches-"))
    s = RenderSettings()
    s.preset = PresetParams.from_dict(PresetManager(work / "p").get(preset_id).params.to_dict())
    s.background.background_id = background
    s.crop.mode, s.crop.ratio = crop
    p = prepare(img_path, work / "c", img_path.stem, s)
    return to_uint8(rnd(img_path, p, s, max_size=1000).rgb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "rapport"))
    ap.add_argument("--backgrounds", nargs="*", default=["studio-gris", "blanc", "bleu-studio", "noel-lumieres",
                                                         "noel-sapin", "fete-or"])
    a = ap.parse_args()
    from photostudio.core.imageio import load_image
    from photostudio.export.exporter import to_uint8
    from photostudio.presets.builtin import BUILTIN_PRESETS

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="planches-"))
    for ip in map(Path, a.images):
        orig = to_uint8(load_image(ip, max_size=1000).rgb)
        tiles = [tile(orig, "Original")]
        for pr in BUILTIN_PRESETS:
            tiles.append(tile(render(ip, pr.id, "original", work=work), pr.name))
        grid(tiles, 4, f"Styles — {ip.stem} (fond d'origine, cadrage d'origine)").save(
            out / f"presets_{ip.stem}.jpg", quality=86)
        tiles = [tile(orig, "Original")]
        from photostudio.background.library import BUILTIN_BACKGROUNDS, BackgroundLibrary

        names = {b.id: b.name for b in BUILTIN_BACKGROUNDS + BackgroundLibrary(work / "bg").all()}
        for bg in a.backgrounds:
            tiles.append(tile(render(ip, "classique", bg, ("bust", "4:5"), work=work), names.get(bg, bg)))
        grid(tiles, 4, f"Fonds — {ip.stem} (style classique, portrait buste 4:5)").save(
            out / f"fonds_{ip.stem}.jpg", quality=86)
        print("[ok]", ip.name, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
