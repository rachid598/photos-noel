"""Tâches unitaires exécutées par la file d'attente (une photo à la fois)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from ..core.analysis import Analysis
from ..core.pipeline import SessionStats
from ..crop.framing import print_pixel_size
from ..export.exporter import (
    ExportSettings,
    build_name,
    encode_image,
    ensure_not_source,
    to_uint8,
    unique_path,
    write_atomic,
)
from ..qc import checks
from ..render import PhotoEdits, Prepared, RenderSettings, _load_gray, prepare, render

THUMB_SIZE = 320


def prep_key(settings: RenderSettings, edits: PhotoEdits, path: str, mtime: float) -> str:
    """Empreinte de ce qui influence la préparation (méthode de détourage, retouches de masque)."""
    m = {**settings.matting.to_dict(), **edits.matting}
    data = [path, mtime, m.get("mode"), m.get("screen"), settings.spec().kind != "original",
            [s.to_dict() for s in edits.strokes]]
    return hashlib.sha1(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:16]


def task_prepare(photo_id: str, path: str, cache_dir: str, settings_d: dict, edits_d: dict) -> dict:
    settings = RenderSettings.from_dict(settings_d)
    edits = PhotoEdits.from_dict(edits_d)
    p = prepare(path, cache_dir, photo_id, settings, edits)
    return {"prepared": p.to_dict()}


def task_finalize(photo_id: str, path: str, cache_dir: str, settings_d: dict, prepared_d: dict,
                  edits_d: dict, export_d: dict | None = None) -> dict:
    """Rendu réduit (vignette « après »), contrôle qualité."""
    settings = RenderSettings.from_dict(settings_d)
    edits = PhotoEdits.from_dict(edits_d)
    prep = Prepared.from_dict(prepared_d)
    res = render(path, prep, settings, edits, max_size=900)
    an = Analysis.from_dict(prep.analysis)
    issues = checks.check_prepared(an, prep.faces, prep.width, prep.height)
    issues += checks.check_crop(res.crop.flags)
    issues += checks.check_matte(_load_gray(prep.alpha_path), res.method, prep.faces)
    if res.method in ("ai", "hybrid"):
        issues += checks.check_matte_reliability(prep)
    if settings.spec().kind not in ("original", "transparent"):
        issues += checks.check_residue(res.rgb, res.alpha, prep.screen if res.method in ("chroma", "hybrid") else None)
    if export_d:
        es = ExportSettings.from_dict(export_d)
        if es.resize_mode == "print":
            ps = print_pixel_size(settings.crop.ratio, es.dpi, res.rgb.shape[1] > res.rgb.shape[0])
            # taille du cadre en pixels de l'original (res.crop est à l'échelle de l'aperçu)
            full_w = int(res.crop.w * prep.width / max(1, (res.source_size[0])))
            full_h = int(res.crop.h * prep.height / max(1, (res.source_size[1])))
            issues += checks.check_output_resolution(full_w, full_h, ps)
    thumb_dir = Path(cache_dir) / "apres"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    tp = thumb_dir / f"{photo_id}.jpg"
    im = Image.fromarray(to_uint8(res.rgb))
    im.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
    im.save(tp, "JPEG", quality=85)
    return {"issues": [i.to_dict() for i in issues], "review": checks.summarize(issues), "thumb": str(tp)}


def task_export(photo_id: str, path: str, settings_d: dict, prepared_d: dict, edits_d: dict,
                export_d: dict, dest: str, sources: set) -> dict:
    settings = RenderSettings.from_dict(settings_d)
    edits = PhotoEdits.from_dict(edits_d)
    prep = Prepared.from_dict(prepared_d)
    es = ExportSettings.from_dict(export_d)
    res = render(path, prep, settings, edits, max_size=None)
    alpha = res.alpha if es.format == "png_alpha" else None
    landscape = res.rgb.shape[1] > res.rgb.shape[0]
    ps = print_pixel_size(settings.crop.ratio, es.dpi, landscape) if es.resize_mode == "print" else None
    data, _ = encode_image(res.rgb, alpha, es, res.exif, ps)
    d = Path(dest)
    ensure_not_source(d, sources)
    write_atomic(d, data)
    return {"path": str(d)}


def plan_export_paths(items: list, es: ExportSettings, out_dir: Path) -> dict[str, Path]:
    """Calcule les noms de sortie (avant le traitement parallèle) sans collision."""
    from ..export.exporter import FORMATS

    ext = FORMATS.get(es.format, FORMATS["jpeg"])[1]
    reserved: set[str] = set()
    out = {}
    for i, it in enumerate(items):
        base = build_name(es, Path(it.path), i)
        out[it.id] = unique_path(out_dir, base, ext, reserved, es.overwrite)
    return out


def session_from_items(items: list) -> SessionStats:
    ans = [Analysis.from_dict(it.prepared["analysis"]) for it in items if it.prepared]
    return SessionStats.from_analyses(ans)

