#!/usr/bin/env python3
"""Construit la banque de test de 110 photographies de PhotoStudio École.

    python scripts/testbank/build_testbank.py            # télécharge les références manquantes + variantes
    python scripts/testbank/build_testbank.py --offline  # variantes seulement (références déjà présentes)

Organisation :
    testbank/SOURCES.json                 sources, auteurs, licences (références)
    testbank/references/<catégorie>/*.jpg images de référence (versionnées : licences libres)
    testbank/degradees/<dégradation>/*.jpg variantes générées (non versionnées, reproductibles)
    testbank/MANIFEST.json                liste des 110 images : référence, dégradation, graine

Les références proviennent exclusivement de Wikimedia Commons sous licence
CC0, domaine public, CC BY ou CC BY-SA : redistribution autorisée avec
attribution (et partage à l'identique pour BY-SA — les variantes dégradées
sont distribuées sous la même licence que leur référence).
Chaque référence est une vignette Wikimedia standard de 1 280 px de large.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BANK = ROOT / "testbank"
UA = {"User-Agent": "PhotoStudioEcoleTestBank/1.1 (https://github.com/rachid598/photos-noel)"}
MAX_SIDE = 1600
TOTAL = 110


def _get(url: str, tries: int = 3) -> bytes:
    """Téléchargement respectueux des limites de Wikimedia (attente progressive sur 429)."""
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and i < tries - 1:
                wait = min(120, int(e.headers.get("Retry-After") or 0)) or min(120, 60 * (i + 1))
                print(f"  limite de débit Wikimedia : nouvel essai dans {wait} s", flush=True)
                time.sleep(wait)
                continue
            raise


def download_reference(entry: dict) -> Path:
    dest = BANK / "references" / entry["categorie"] / f"{entry['id']}.jpg"
    if dest.exists():
        return dest
    q = urllib.parse.urlencode({"action": "query", "titles": entry["titre"], "prop": "imageinfo",
                                "iiprop": "url", "iiurlwidth": 1280, "format": "json"})
    info = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + q))
    page = next(iter(info["query"]["pages"].values()))
    ii = page["imageinfo"][0]
    url = ii.get("thumburl") or ii["url"]
    url = url.replace("thumb.wikimedia.org", "upload.wikimedia.org").split("?")[0]
    im = Image.open(io.BytesIO(_get(url)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if "recadrage" in entry:  # recadrage documenté (x0, y0, x1, y1 en fractions)
        x0, y0, x1, y1 = entry["recadrage"]
        im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, "JPEG", quality=92)  # métadonnées non copiées (pas d'EXIF/GPS)
    time.sleep(5.0)
    return dest


def plan(refs: list[dict]) -> list[dict]:
    """Paires (référence, dégradation) toutes distinctes, réparties équitablement :
    à chaque tour, chaque référence reçoit une dégradation différente (décalage
    circulaire), jusqu'à atteindre le total de 110 images."""
    from photostudio.testing.degrade import DEGRADATIONS

    kinds = list(DEGRADATIONS)
    n_var = TOTAL - len(refs)
    items, seen = [], set()
    for turn in range(len(kinds)):
        for i, ref in enumerate(refs):
            if len(items) >= n_var:
                return items
            kind = kinds[(i + turn) % len(kinds)]
            if (ref["id"], kind) in seen or (kind == "fond_vert_irregulier" and ref.get("groupe")):
                continue
            seen.add((ref["id"], kind))
            seed = int(hashlib.sha1(f"{ref['id']}:{kind}".encode()).hexdigest()[:8], 16)
            items.append({"reference": ref["id"], "degradation": kind, "graine": seed})
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    sources = json.loads((BANK / "SOURCES.json").read_text(encoding="utf-8"))
    refs = sources["references"]
    paths = {}
    for r in refs:
        p = BANK / "references" / r["categorie"] / f"{r['id']}.jpg"
        if not p.exists():
            if a.offline:
                print(f"[manquant] {p}")
                continue
            print(f"[téléchargement] {r['titre']}", flush=True)
            try:
                p = download_reference(r)
            except Exception as exc:  # référence indisponible pour l'instant : on continue
                print(f"  [reporté] {r['id']} : {exc}", flush=True)
                continue
        paths[r["id"]] = p
    refs = [r for r in refs if r["id"] in paths]

    from photostudio.core.color import srgb_to_linear
    from photostudio.matting.engine import MattingSettings, compute_alpha
    from photostudio.testing.degrade import degrade

    manifest = [{"fichier": str(paths[r["id"]].relative_to(BANK)), "reference": r["id"], "degradation": None,
                 "categorie": r["categorie"]} for r in refs]
    alphas: dict[str, np.ndarray] = {}
    for it in plan(refs):
        ref = next(r for r in refs if r["id"] == it["reference"])
        img = np.asarray(Image.open(paths[ref["id"]]).convert("RGB"))
        alpha = None
        if it["degradation"] == "fond_vert_irregulier":
            if ref["id"] not in alphas:
                alphas[ref["id"]] = compute_alpha(srgb_to_linear(img / 255.0), MattingSettings(mode="ai")).alpha
            alpha = alphas[ref["id"]]
        out = degrade(img, it["degradation"], it["graine"], alpha)
        dest = BANK / "degradees" / it["degradation"] / f"{ref['id']}__{it['degradation']}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if it["degradation"] == "jpeg_excessif":
            dest.write_bytes(_jpeg_bytes(out, 95))
        else:
            Image.fromarray(out).save(dest, "JPEG", quality=93)
        manifest.append({"fichier": str(dest.relative_to(BANK)), "reference": ref["id"],
                         "degradation": it["degradation"], "graine": it["graine"], "categorie": ref["categorie"],
                         "licence": ref["licence"]})
    (BANK / "MANIFEST.json").write_text(json.dumps({"total": len(manifest), "images": manifest},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Banque prête : {len(manifest)} images ({len(refs)} références).")
    return 0


def _jpeg_bytes(arr: np.ndarray, q: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return buf.getvalue()


if __name__ == "__main__":
    raise SystemExit(main())
