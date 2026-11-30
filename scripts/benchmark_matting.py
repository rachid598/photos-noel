#!/usr/bin/env python3
"""Banc d'essai objectif du détourage sur CPU : MODNet, BiRefNet, chroma key, hybride.

Données : P3M-500-NP (portraits réels + alpha de vérité terrain, jeu P3M-10K).
Le jeu n'est PAS redistribué : il est téléchargé localement par
``scripts/testbank/fetch_p3m.py`` (conditions d'utilisation de P3M-10K :
recherche, non commercial).

Deux scénarios :
  1. « fond_ordinaire » : photo P3M telle quelle (MODNet, BiRefNet lite, BiRefNet portrait) ;
  2. « fond_vert » : sujet P3M recomposé sur un fond vert irrégulièrement éclairé
     avec ombre portée, à partir de l'alpha de vérité terrain
     (chroma seul, MODNet, hybride, BiRefNet).

Chaque méthode tourne dans un sous-processus séparé : vitesse et mémoire
maximale (RSS) sont mesurées indépendamment.

    python scripts/benchmark_matting.py --n 40 --methods modnet hybrid chroma birefnet_lite birefnet_portrait
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ.get("PHOTOSTUDIO_TESTDATA", ROOT / "testbank" / "_local"))
P3M = DATA / "p3m" / "P3M_500_NP.parquet"
BIREF = {"birefnet_lite": DATA / "models" / "birefnet_lite.onnx",
         "birefnet_portrait": DATA / "models" / "birefnet_portrait.onnx"}


def load_p3m(n: int, max_side: int = 1600, seed: int = 0):
    import pyarrow.parquet as pq
    from PIL import Image

    t = pq.read_table(P3M)
    idx = np.random.default_rng(seed).choice(t.num_rows, size=min(n, t.num_rows), replace=False)
    for i in sorted(idx.tolist()):
        row = t.slice(i, 1).to_pylist()[0]
        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        al = Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L")
        s = max_side / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.LANCZOS)
            al = al.resize(im.size, Image.Resampling.LANCZOS)
        yield i, np.asarray(im), np.asarray(al, np.float32) / 255.0


def green_composite(img8: np.ndarray, alpha: np.ndarray, seed: int) -> np.ndarray:
    """Recompose le sujet sur un fond vert inégal avec ombre portée (alpha exact connu)."""
    import cv2

    from photostudio.core.color import linear_to_srgb, srgb_to_linear

    rng = np.random.default_rng(seed)
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.1, 0.4)
    light = 1.0 - rng.uniform(0.25, 0.5) * (((xx / w) - cx) ** 2 + ((yy / h) - cy) ** 2)
    green = srgb_to_linear(np.array([rng.uniform(40, 80), rng.uniform(150, 190), rng.uniform(60, 95)], np.float32) / 255)
    bg = green[None, None] * light[..., None]
    sh = np.zeros_like(alpha)
    dx, dy = int(w * 0.04), int(h * 0.02)
    sh[dy:, dx:] = alpha[:h - dy, :w - dx]
    sh = cv2.GaussianBlur(sh, (0, 0), max(h, w) * 0.02)
    bg = bg * (1 - 0.35 * sh)[..., None]
    fg = srgb_to_linear(img8 / 255.0)
    # léger reflet vert sur les bords (spill réaliste)
    edge = np.clip((1 - alpha) * alpha * 4, 0, 1)[..., None]
    fg = fg * (1 - 0.25 * edge) + green[None, None] * 0.25 * edge
    out = fg * alpha[..., None] + bg * (1 - alpha[..., None])
    noise = rng.normal(0, 0.006, out.shape).astype(np.float32)
    return (np.clip(linear_to_srgb(np.clip(out + noise, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)


def peak_rss_mb() -> float:
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 / 1024 if sys.platform == "darwin" else r / 1024
    except Exception:
        return 0.0


def run_worker(method: str, scenario: str, n: int, out_json: str) -> None:
    from photostudio.core.color import srgb_to_linear
    from photostudio.eval.metrics import matting_metrics
    from photostudio.matting import ai
    from photostudio.matting.engine import MattingSettings, compute_alpha, refine_ai

    rows = []
    base_rss = peak_rss_mb()
    warm = False
    for i, img8, gt in load_p3m(n):
        if scenario == "fond_vert":
            img8 = green_composite(img8, gt, seed=i)
        lin = srgb_to_linear(img8 / 255.0)
        if not warm:  # première inférence (chargement du modèle) exclue du chronométrage
            _predict(method, lin, ai, compute_alpha, MattingSettings, refine_ai)
            warm = True
        t = time.perf_counter()
        a = _predict(method, lin, ai, compute_alpha, MattingSettings, refine_ai)
        dt = time.perf_counter() - t
        m = matting_metrics(a, gt)
        m.update(index=i, seconds=dt, w=int(gt.shape[1]), h=int(gt.shape[0]))
        rows.append(m)
    json.dump({"method": method, "scenario": scenario, "rows": rows, "peak_rss_mb": peak_rss_mb(),
               "base_rss_mb": base_rss}, open(out_json, "w"))


def _predict(method, lin, ai, compute_alpha, MattingSettings, refine_ai):
    import cv2

    if method == "modnet":
        return compute_alpha(lin, MattingSettings(mode="ai")).alpha
    if method == "chroma":
        return compute_alpha(lin, MattingSettings(mode="chroma", screen="green")).alpha
    if method == "hybrid":
        return compute_alpha(lin, MattingSettings(mode="hybrid", screen="green")).alpha
    if method.startswith("birefnet"):
        low = ai.birefnet_matte(lin, str(BIREF[method]))
        h, w = lin.shape[:2]
        return np.clip(cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
    raise ValueError(method)


def summarize(res: dict) -> dict:
    rows = res["rows"]
    keys = ["sad", "mse", "mad", "grad", "mad_contour", "iou", "seconds"]
    s = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    s["iou_min"] = float(min(r["iou"] for r in rows))
    s["n"] = len(rows)
    s["peak_rss_mb"] = res["peak_rss_mb"]
    s["method"], s["scenario"] = res["method"], res["scenario"]
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--methods", nargs="+", default=["modnet", "chroma", "hybrid", "birefnet_lite", "birefnet_portrait"])
    ap.add_argument("--out", default=str(ROOT / "benchmark_results"))
    ap.add_argument("--worker", nargs=4, metavar=("METHOD", "SCENARIO", "N", "JSON"))
    a = ap.parse_args()
    if a.worker:
        run_worker(a.worker[0], a.worker[1], int(a.worker[2]), a.worker[3])
        return 0
    if not P3M.exists():
        print(f"Jeu P3M absent ({P3M}). Lancez : python scripts/testbank/fetch_p3m.py")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for m in a.methods:
        if m.startswith("birefnet") and not BIREF[m].exists():
            print(f"[ignoré] {m} : modèle absent ({BIREF[m]}) — scripts/testbank/fetch_p3m.py --birefnet")
            continue
        if m == "modnet" or m.startswith("birefnet"):
            plan.append((m, "fond_ordinaire"))
        plan.append((m, "fond_vert"))
    results = []
    for m, sc in plan:
        js = out / f"matting_{m}_{sc}.json"
        print(f"→ {m} / {sc} …", flush=True)
        t = time.time()
        subprocess.run([sys.executable, __file__, "--worker", m, sc, str(a.n), str(js)], check=True)
        r = summarize(json.load(open(js)))
        results.append(r)
        print(f"   IoU {r['iou']:.4f}  SAD {r['sad']:.2f}  MAD contour {r['mad_contour']:.4f}  "
              f"{r['seconds']:.2f} s/img  RAM {r['peak_rss_mb']:.0f} Mo  ({time.time() - t:.0f} s)", flush=True)
    json.dump(results, open(out / "matting_summary.json", "w"), indent=1)
    lines = ["| Scénario | Méthode | IoU moy. | IoU min | SAD | MSE ×10³ | Grad | MAD contour | s / image | RAM max (Mo) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['scenario']} | {r['method']} | {r['iou']:.4f} | {r['iou_min']:.3f} | {r['sad']:.2f} | "
                     f"{r['mse'] * 1000:.2f} | {r['grad']:.2f} | {r['mad_contour']:.4f} | {r['seconds']:.2f} | "
                     f"{r['peak_rss_mb']:.0f} |")
    md = "\n".join(lines) + "\n"
    (out / "matting_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
