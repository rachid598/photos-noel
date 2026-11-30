#!/usr/bin/env python3
"""Récupère localement les données NON redistribuées du banc d'essai :

- P3M-500-NP (500 portraits réels + alpha de vérité terrain), extrait de
  P3M-10K (Li et al., « Privacy-Preserving Portrait Matting », ACM MM 2021).
  Conditions d'origine : usage de recherche, non commercial
  (https://github.com/JizhiziLi/P3M). Miroir utilisé : huggingface.co/datasets/nobg/P3M-10K.
- (--birefnet) modèles BiRefNet ONNX (MIT) pour la comparaison de détourage.

Les fichiers sont placés dans testbank/_local/ (ignoré par Git) et ne doivent
pas être republiés.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "testbank" / "_local"
FILES = {
    "p3m/P3M_500_NP.parquet": "https://huggingface.co/datasets/nobg/P3M-10K/resolve/main/data/P3M_500_NP-00000-of-00001.parquet",
}
BIREFNET = {
    "models/birefnet_lite.onnx": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
    "models/birefnet_portrait.onnx": "https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/resolve/main/onnx/model.onnx",
}


def get(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[ok] {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[téléchargement] {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "testbank-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--birefnet", action="store_true", help="télécharger aussi BiRefNet (≈ 1,2 Go)")
    a = ap.parse_args()
    print("P3M-10K : usage de recherche non commercial uniquement ; ne pas republier.")
    for rel, url in FILES.items():
        get(url, LOCAL / rel)
    if a.birefnet:
        for rel, url in BIREFNET.items():
            get(url, LOCAL / rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
