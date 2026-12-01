#!/usr/bin/env python3
"""Banc d'essai automatique de la QUALITÉ de retouche.

Pour chaque image de référence et chaque dégradation (voir
photostudio/testing/degrade.py), on mesure l'écart à la référence :
  - avant correction  : variante dégradée  vs référence ;
  - après correction  : résultat PhotoStudio vs référence.
Métriques : ΔE00 moyen (CIEDE2000), ΔE00 p95, SSIM, PSNR ; détourage (IoU,
SAD, MAD contour) pour le fond vert lorsque l'alpha de vérité est connu.

Sources :
  --source testbank : banque redistribuable (testbank/MANIFEST.json) ;
  --source p3m      : portraits P3M-500-NP locaux (non redistribués), alpha exact.

Le style « Correction automatique uniquement » est utilisé (objectif :
retrouver la référence, sans effet créatif). Les dégradations
irréversibles (flou, JPEG, bruit) servent à vérifier l'absence de
régression et le signalement par le contrôle qualité.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# critère du contrôle qualité attendu pour chaque dégradation (None : non applicable)
EXPECTED_QC = {"sous_exposition": "exposition", "surexposition": "exposition", "flou": "flou",
               "fond_vert_irregulier": None, "balance_blancs": None, "bruit": None,
               "dominante_verte": None, "jpeg_excessif": None}


def run_pipeline(img8: np.ndarray, preset_id: str, background: str = "original", workdir: Path | None = None):
    import tempfile

    from photostudio.export.exporter import to_uint8
    from photostudio.presets.builtin import PresetManager
    from photostudio.presets.model import PresetParams
    from photostudio.qc import checks
    from photostudio.render import RenderSettings, prepare, render

    work = workdir or Path(tempfile.mkdtemp(prefix="psq-"))
    src = work / "img.png"
    Image.fromarray(img8).save(src)
    s = RenderSettings()
    s.preset = PresetParams.from_dict(PresetManager(work / "presets").get(preset_id).params.to_dict())
    s.background.background_id = background
    s.crop.mode, s.crop.ratio = "original", "original"
    p = prepare(src, work / "cache", "x", s)
    r = render(src, p, s)
    from photostudio.core.analysis import Analysis

    issues = checks.check_prepared(Analysis.from_dict(p.analysis), p.faces, p.width, p.height)
    if background != "original":  # comme dans l'application : seulement si le fond est remplacé
        issues += checks.check_matte_reliability(p)
    return to_uint8(r.rgb), r.alpha, [i.code for i in issues if i.severity == "warning"], p


def references(source: str, n: int):
    if source == "p3m":
        from benchmark_matting import load_p3m

        for i, img8, gt in load_p3m(n, max_side=1200, seed=3):
            yield f"p3m_{i}", img8, gt
    else:
        bank = ROOT / "testbank"
        man = json.loads((bank / "MANIFEST.json").read_text(encoding="utf-8"))
        for it in man["images"]:
            if it["degradation"] is None:
                yield it["reference"], np.asarray(Image.open(bank / it["fichier"]).convert("RGB")), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["testbank", "p3m"], default="testbank")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--preset", default="auto")
    ap.add_argument("--out", default=str(ROOT / "benchmark_results"))
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    from photostudio.core.color import srgb_to_linear
    from photostudio.eval.metrics import matting_metrics, retouch_metrics
    from photostudio.matting.engine import MattingSettings, compute_alpha
    from photostudio.testing.degrade import DEGRADATIONS, degrade

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / f"qualite_{a.source}.partiel.jsonl"  # reprise possible après interruption
    rows = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()] if partial.exists() else []
    done = {(r["reference"], r["degradation"]) for r in rows}
    t0 = time.time()
    for ref_id, ref8, gt in references(a.source, a.n):
        if all((ref_id, k) in done for k in DEGRADATIONS):
            continue
        alpha = gt
        if alpha is None:
            alpha = compute_alpha(srgb_to_linear(ref8 / 255.0), MattingSettings(mode="ai")).alpha
        for kind in DEGRADATIONS:
            if (ref_id, kind) in done:
                continue
            seed = int.from_bytes(f"{ref_id}:{kind}".encode()[:8].ljust(8, b"_"), "little") % (2 ** 31)
            deg = degrade(ref8, kind, seed, alpha)
            green = kind == "fond_vert_irregulier"
            out8, out_a, flags, prep = run_pipeline(deg, a.preset, "transparent" if green else "original")
            row = {"reference": ref_id, "degradation": kind, "qc": flags}
            if green:
                mask = alpha > 0.5
                row["avant"] = retouch_metrics(deg, ref8, mask)
                row["apres"] = retouch_metrics(out8, ref8, mask)
                if out_a is not None:
                    row["detourage"] = matting_metrics(out_a, alpha)
                    row["detourage"]["verite_terrain"] = gt is not None
            else:
                row["avant"] = retouch_metrics(deg, ref8)
                row["apres"] = retouch_metrics(out8, ref8)
            rows.append(row)
            with open(partial, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{ref_id:>14} {kind:<22} ΔE00 {row['avant']['delta_e00']:6.2f} → {row['apres']['delta_e00']:6.2f}"
                  f"  SSIM {row['avant']['ssim']:.3f} → {row['apres']['ssim']:.3f}  QC {','.join(flags) or '-'}",
                  flush=True)
    (out / f"qualite_{a.source}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"Source : {a.source} — {len({r['reference'] for r in rows})} références — style « {a.preset} » — "
             f"{time.time() - t0:.0f} s", "",
             "| Dégradation | ΔE00 avant | ΔE00 après | Gain | SSIM avant | SSIM après | Signalées par le QC |",
             "|---|---|---|---|---|---|---|"]
    for kind in DEGRADATIONS:
        rr = [r for r in rows if r["degradation"] == kind]
        if not rr:
            continue
        key = "delta_e00_sujet" if kind == "fond_vert_irregulier" else "delta_e00"
        b = np.mean([r["avant"].get(key, r["avant"]["delta_e00"]) for r in rr])
        f = np.mean([r["apres"].get(key, r["apres"]["delta_e00"]) for r in rr])
        sb = np.mean([r["avant"]["ssim"] for r in rr])
        sf = np.mean([r["apres"]["ssim"] for r in rr])
        code = EXPECTED_QC.get(kind)
        flagged = f"{sum(1 for r in rr if code in r['qc'])}/{len(rr)}" if code else "—"
        lines.append(f"| {kind} | {b:.2f} | {f:.2f} | {100 * (b - f) / max(b, 1e-6):+.0f} % | {sb:.3f} | {sf:.3f} | "
                     f"{flagged} |")
    gr = [r for r in rows if r.get("detourage")]
    if gr:
        lines += ["", f"Détourage fond vert (hybride) : IoU moyen {np.mean([r['detourage']['iou'] for r in gr]):.4f}, "
                      f"MAD contour {np.mean([r['detourage']['mad_contour'] for r in gr]):.4f}"]
    md = "\n".join(lines) + "\n"
    (out / f"qualite_{a.source}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
