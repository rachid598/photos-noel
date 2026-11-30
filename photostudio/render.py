"""Assemblage du pipeline complet d'une photographie.

    préparation (une fois par photo, à résolution réduite) :
        lecture → détection fond vert/bleu → visages → matte IA → analyse
    rendu (prévisualisation ou export pleine résolution) :
        lecture → alpha → despill → développement → fond → finition → recadrage

Toutes les fonctions sont pures (pas d'état global) et sérialisables, afin de
pouvoir être exécutées dans des processus séparés.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .background.compose import BackgroundSettings, composite
from .background.library import BUILTIN_BACKGROUNDS, BackgroundSpec, render_background
from .core.analysis import Analysis, analyze
from .core.imageio import load_image
from .core.pipeline import Adjustments, DevelopParams, SessionStats, develop, finish, resolve_params
from .crop.faces import detect_faces
from .crop.framing import CropAdjust, CropResult, CropSettings, compute_crop
from .matting import ai, chroma
from .matting.engine import (MattingSettings, Stroke, compute_alpha, estimate_foreground,
                             resolve_method)
from .presets.model import PresetParams

log = logging.getLogger(__name__)

PREP_SIZE = 1024  # résolution de préparation (analyse, visages, alpha de référence)
PREVIEW_SIZE = 1400


@dataclass
class RenderSettings:
    """Réglages globaux du lot (choisis par l'utilisateur)."""
    preset: PresetParams = field(default_factory=PresetParams)
    intensity: float = 1.0
    matting: MattingSettings = field(default_factory=MattingSettings)
    background: BackgroundSettings = field(default_factory=BackgroundSettings)
    background_spec: dict | None = None
    crop: CropSettings = field(default_factory=CropSettings)
    session: SessionStats | None = None

    def to_dict(self) -> dict:
        return {
            "preset": self.preset.to_dict(),
            "intensity": self.intensity,
            "matting": self.matting.to_dict(),
            "background": self.background.to_dict(),
            "background_spec": self.background_spec,
            "crop": self.crop.to_dict(),
            "session": self.session.to_dict() if self.session else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RenderSettings":
        return cls(
            preset=PresetParams.from_dict(d.get("preset", {})),
            intensity=float(d.get("intensity", 1.0)),
            matting=MattingSettings.from_dict(d.get("matting")),
            background=BackgroundSettings.from_dict(d.get("background")),
            background_spec=d.get("background_spec"),
            crop=CropSettings.from_dict(d.get("crop")),
            session=SessionStats.from_dict(d["session"]) if d.get("session") else None,
        )

    def spec(self) -> BackgroundSpec:
        if self.background_spec:
            s = self.background_spec
            return BackgroundSpec(s["id"], s.get("name", ""), s.get("category", ""), s["kind"],
                                  [tuple(c) for c in s.get("colors", [])], s.get("params", {}), s.get("path"))
        for b in BUILTIN_BACKGROUNDS:
            if b.id == self.background.background_id:
                return b
        return BUILTIN_BACKGROUNDS[0]


@dataclass
class PhotoEdits:
    """Retouches manuelles propres à une photo."""
    adjustments: Adjustments = field(default_factory=Adjustments)
    strokes: list = field(default_factory=list)  # list[Stroke]
    crop_adjust: CropAdjust = field(default_factory=CropAdjust)
    matting: dict = field(default_factory=dict)  # surcharges de MattingSettings

    def to_dict(self) -> dict:
        return {"adjustments": self.adjustments.to_dict(), "strokes": [s.to_dict() for s in self.strokes],
                "crop_adjust": self.crop_adjust.to_dict(), "matting": dict(self.matting)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "PhotoEdits":
        d = d or {}
        return cls(Adjustments.from_dict(d.get("adjustments")),
                   [Stroke.from_dict(s) for s in d.get("strokes", [])],
                   CropAdjust.from_dict(d.get("crop_adjust")), dict(d.get("matting", {})))


@dataclass
class Prepared:
    """Résultat de la préparation d'une photo (mis en cache, JSON + fichiers)."""
    analysis: dict
    faces: list
    screen: str | None
    screen_confidence: float
    width: int
    height: int
    matte_path: str | None = None  # matte IA (PNG 8 bits, résolution d'inférence)
    alpha_path: str | None = None  # alpha de référence (PNG, PREP_SIZE)
    method: str = "none"

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "Prepared":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


def _save_gray(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "L").save(path, "PNG", compress_level=3)


def _load_gray(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), np.float32) / 255.0


def needs_matting(settings: RenderSettings) -> bool:
    return settings.spec().kind != "original" and settings.matting.mode != "none"


def effective_matting(settings: RenderSettings, edits: PhotoEdits | None) -> MattingSettings:
    m = MattingSettings.from_dict({**settings.matting.to_dict(), **(edits.matting if edits else {})})
    return m


def prepare(path: str | Path, cache_dir: str | Path, photo_id: str, settings: RenderSettings,
            edits: PhotoEdits | None = None) -> Prepared:
    """Analyse une photo à résolution réduite et calcule la matte IA si utile."""
    cache_dir = Path(cache_dir)
    img = load_image(path, max_size=PREP_SIZE)
    rgb = img.rgb
    W, H = img.original_size
    # dimensions réelles (pleine résolution) sans décoder
    try:
        from .core.imageio import image_size

        W, H = image_size(path)
    except Exception:
        pass
    faces = detect_faces(rgb)
    msets = effective_matting(settings, edits)
    if msets.screen in ("green", "blue"):
        screen = chroma.ScreenInfo(msets.screen, 1.0)
    else:
        screen = chroma.detect_screen(rgb)
    ai_ok = ai.is_available()
    method = resolve_method(msets, screen, ai_ok)
    matte_path = None
    ai_matte = None
    if method in ("ai", "hybrid"):
        ai_matte = ai.modnet_matte(rgb)
        mp = cache_dir / "mattes" / f"{photo_id}.png"
        _save_gray(mp, ai_matte)
        matte_path = str(mp)
    alpha = None
    if method != "none":
        res = compute_alpha(rgb, msets, ai_matte, (edits.strokes if edits else None), ai_ok=ai_ok)
        alpha = res.alpha
    alpha_path = None
    if alpha is not None:
        ap = cache_dir / "alphas" / f"{photo_id}.png"
        _save_gray(ap, alpha)
        alpha_path = str(ap)
        if screen.kind and method in ("chroma", "hybrid"):
            rgb = chroma.despill(rgb, alpha, screen.kind, msets.despill)
    an = analyze(rgb, alpha, faces)
    return Prepared(analysis=an.to_dict(), faces=faces, screen=screen.kind,
                    screen_confidence=float(screen.confidence), width=int(W), height=int(H),
                    matte_path=matte_path, alpha_path=alpha_path, method=method)


@dataclass
class RenderResult:
    rgb: np.ndarray  # linéaire float32, recadré
    alpha: np.ndarray | None  # alpha recadré (pour le PNG transparent)
    crop: CropResult
    method: str
    params: DevelopParams
    before: np.ndarray | None = None  # original recadré (comparaison avant/après)
    full_alpha: np.ndarray | None = None
    exif: bytes | None = None
    source_size: tuple = (0, 0)


class StageCache:
    """Cache des étapes intermédiaires pour une prévisualisation interactive fluide."""

    def __init__(self):
        self.store: dict[str, tuple[str, object]] = {}

    def get(self, stage: str, key: str):
        v = self.store.get(stage)
        if v and v[0] == key:
            return v[1]
        return None

    def put(self, stage: str, key: str, value) -> None:
        # les clés sont chaînées (chaque étape inclut la clé de la précédente) :
        # une étape obsolète ne correspond plus et sera recalculée.
        self.store[stage] = (key, value)

    def clear(self) -> None:
        self.store.clear()


def _h(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def render(path: str | Path, prepared: Prepared, settings: RenderSettings, edits: PhotoEdits | None = None,
           max_size: int | None = None, cache: StageCache | None = None, with_before: bool = False,
           apply_crop: bool = True) -> RenderResult:
    """Rendu final (prévisualisation si ``max_size``, sinon pleine résolution)."""
    edits = edits or PhotoEdits()
    k_load = _h([str(path), max_size])
    loaded = cache.get("load", k_load) if cache else None
    if loaded is None:
        loaded = load_image(path, max_size=max_size)
        if cache:
            cache.put("load", k_load, loaded)
    rgb = loaded.rgb
    H, W = rgb.shape[:2]
    spec = settings.spec()
    replace = spec.kind != "original"
    msets = effective_matting(settings, edits)

    # --- Alpha + despill
    k_alpha = _h([k_load, replace, msets.to_dict(), [s.to_dict() for s in edits.strokes], prepared.screen,
                  prepared.method])
    st = cache.get("alpha", k_alpha) if cache else None
    if st is None:
        alpha = None
        method = "none"
        subject_src = rgb
        if replace and msets.mode != "none":
            ai_matte = _load_gray(prepared.matte_path)
            if msets.screen == "auto" and prepared.screen:
                msets = MattingSettings.from_dict({**msets.to_dict(), "screen": prepared.screen})
            ai_ok = ai_matte is not None or ai.is_available()
            res = compute_alpha(rgb, msets, ai_matte, edits.strokes, ai_ok=ai_ok)
            alpha, method = res.alpha, res.method
            if alpha is not None:
                if res.screen and method in ("chroma", "hybrid"):
                    subject_src = chroma.despill(rgb, alpha, res.screen, msets.despill)
                if method in ("ai", "hybrid"):
                    subject_src = estimate_foreground(subject_src, alpha)
        elif loaded.alpha is not None:
            alpha, method = loaded.alpha, "source"
        st = (alpha, method, subject_src)
        if cache:
            cache.put("alpha", k_alpha, st)
    alpha, method, subject_src = st

    # --- Développement
    an = Analysis.from_dict(prepared.analysis)
    params = resolve_params(settings.preset, an, settings.intensity, settings.session, edits.adjustments)
    k_dev = _h([k_alpha, params.__dict__])
    subject = cache.get("develop", k_dev) if cache else None
    if subject is None:
        subject = develop(subject_src, params)
        if cache:
            cache.put("develop", k_dev, subject)

    # --- Fond
    transparent = spec.kind == "transparent"
    if replace and alpha is not None and not transparent:
        bs = settings.background
        bg = render_background(spec, W, H, bs.zoom, (bs.offset_x, bs.offset_y))
        out = composite(subject, alpha, bg, bs)
        finish_alpha = alpha
    else:
        out = subject
        finish_alpha = alpha if transparent else None
    detail_scale = max(H, W) / max(prepared.width, prepared.height, 1)
    out = finish(out, params, finish_alpha, detail_scale=detail_scale)

    # --- Recadrage
    alpha_small = _load_gray(prepared.alpha_path)
    crop = compute_crop(prepared.width, prepared.height, prepared.faces, settings.crop, alpha_small,
                        edits.crop_adjust)
    sx, sy = W / max(prepared.width, 1), H / max(prepared.height, 1)
    scaled = CropResult(crop.x * sx, crop.y * sy, crop.w * sx, crop.h * sy, crop.flags)
    before = None
    if apply_crop:
        x0, y0, cw, ch = scaled.as_int(W, H)
        out = out[y0:y0 + ch, x0:x0 + cw]
        a_c = alpha[y0:y0 + ch, x0:x0 + cw] if alpha is not None else None
        if with_before:
            before = rgb[y0:y0 + ch, x0:x0 + cw]
    else:
        a_c = alpha
        if with_before:
            before = rgb
    return RenderResult(np.ascontiguousarray(out), None if a_c is None else np.ascontiguousarray(a_c), scaled,
                        method, params, before, alpha, loaded.exif, (W, H))
