#!/usr/bin/env python3
"""Récupère localement des portraits depuis Pexels, Unsplash ou Pixabay, avec
VOTRE clé d'API, dans le respect des conditions de ces services :

- les images restent dans testbank/_local/stock/ (ignoré par Git) et ne sont
  jamais republiées : les licences Pexels, Unsplash et Pixabay autorisent
  l'usage et la modification gratuits, mais interdisent de redistribuer les
  photos telles quelles dans une collection ;
- l'auteur, la page source et la licence de chaque photo sont enregistrés
  dans testbank/_local/stock/SOURCES_LOCAL.json ;
- Unsplash : le téléchargement est signalé via « download_location »,
  comme l'exigent leurs règles d'API.

    PEXELS_API_KEY=… python scripts/testbank/fetch_stock.py pexels "school portrait" --n 20
    UNSPLASH_ACCESS_KEY=… python scripts/testbank/fetch_stock.py unsplash "portrait headshot"
    PIXABAY_API_KEY=… python scripts/testbank/fetch_stock.py pixabay "portrait"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "testbank" / "_local" / "stock"


def get_json(url, headers):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60))


def download(url, dest, headers=None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "testbank-fetch/1.0"})
    dest.write_bytes(urllib.request.urlopen(req, timeout=120).read())


def pexels(q, n, key):
    h = {"Authorization": key, "User-Agent": "testbank-fetch/1.0"}
    r = get_json(f"https://api.pexels.com/v1/search?{urllib.parse.urlencode({'query': q, 'per_page': n, 'orientation': 'portrait'})}", h)
    for p in r["photos"]:
        yield (f"pexels_{p['id']}.jpg", p["src"]["large2x"],
               {"source": p["url"], "auteur": p["photographer"], "licence": "Licence Pexels", "licence_url": "https://www.pexels.com/license/"}, None)


def unsplash(q, n, key):
    h = {"Authorization": f"Client-ID {key}", "Accept-Version": "v1"}
    r = get_json(f"https://api.unsplash.com/search/photos?{urllib.parse.urlencode({'query': q, 'per_page': n, 'orientation': 'portrait'})}", h)
    for p in r["results"]:
        yield (f"unsplash_{p['id']}.jpg", p["urls"]["regular"],
               {"source": p["links"]["html"], "auteur": p["user"]["name"], "licence": "Licence Unsplash",
                "licence_url": "https://unsplash.com/license"}, (p["links"]["download_location"], h))


def pixabay(q, n, key):
    r = get_json(f"https://pixabay.com/api/?{urllib.parse.urlencode({'key': key, 'q': q, 'per_page': max(3, n), 'image_type': 'photo', 'orientation': 'vertical', 'safesearch': 'true'})}", {})
    for p in r["hits"]:
        yield (f"pixabay_{p['id']}.jpg", p["largeImageURL"],
               {"source": p["pageURL"], "auteur": p["user"], "licence": "Licence Pixabay",
                "licence_url": "https://pixabay.com/service/license-summary/"}, None)


PROVIDERS = {"pexels": ("PEXELS_API_KEY", pexels), "unsplash": ("UNSPLASH_ACCESS_KEY", unsplash),
             "pixabay": ("PIXABAY_API_KEY", pixabay)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("provider", choices=PROVIDERS)
    ap.add_argument("query")
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args()
    env, fn = PROVIDERS[a.provider]
    key = os.environ.get(env)
    if not key:
        print(f"Définissez {env} (clé d'API gratuite du service).")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "SOURCES_LOCAL.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for name, url, meta, track in fn(a.query, a.n, key):
        dest = OUT / name
        if not dest.exists():
            download(url, dest)
            if track:  # exigence de l'API Unsplash
                urllib.request.urlopen(urllib.request.Request(track[0], headers=track[1]), timeout=30).read()
            time.sleep(0.5)
        manifest[name] = {**meta, "redistribuable": False, "requete": a.query}
        print("[ok]", name)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
