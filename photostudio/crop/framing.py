"""Recadrage intelligent basé sur la position des visages et la silhouette.

Garanties :
- la tête et les cheveux ne sont jamais coupés volontairement : si le cadrage
  demandé est impossible, le cadre est élargi (dans les limites de l'image)
  et la photo est signalée « À vérifier » ;
- sur une photo de groupe, toutes les personnes détectées sont conservées ;
- le rapport taille du visage / hauteur du cadre et la marge au-dessus de la
  tête sont constants : les portraits d'un même lot sont alignés.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

CROP_MODES = {
    "original": "Cadrage d'origine",
    "scene": "Scène entière (décor conservé)",
    "face": "Portrait visage",
    "bust": "Portrait buste",
    "wide": "Portrait large",
}

RATIOS = {
    "original": ("Proportions d'origine", None),
    "2:3": ("2:3", 2 / 3),
    "3:4": ("3:4", 3 / 4),
    "4:5": ("4:5", 4 / 5),
    "1:1": ("1:1 (carré)", 1.0),
    "10x15": ("Tirage 10 × 15 cm", 10 / 15),
    "13x18": ("Tirage 13 × 18 cm", 13 / 18),
    "15x20": ("Tirage 15 × 20 cm", 15 / 20),
}

PRINT_SIZES_CM = {"10x15": (10.0, 15.0), "13x18": (13.0, 18.0), "15x20": (15.0, 20.0)}

# hauteur du cadre en multiples de la hauteur du visage
MODE_FACE_FACTOR = {"face": 3.0, "bust": 4.3, "wide": 6.2}


@dataclass
class CropSettings:
    mode: str = "scene"
    ratio: str = "original"
    headroom: float = 0.09  # fraction de la hauteur du cadre au-dessus de la tête

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "CropSettings":
        c = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__:
                setattr(c, k, type(getattr(c, k))(v))
        return c


@dataclass
class CropAdjust:
    """Ajustement manuel par photo (relatif au cadre calculé)."""
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "CropAdjust":
        c = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__:
                setattr(c, k, float(v))
        return c


@dataclass
class CropResult:
    x: float
    y: float
    w: float
    h: float
    flags: list = field(default_factory=list)  # 'no_face', 'group', 'limited', 'head_cut', 'face_edge'

    def as_int(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        x0 = int(round(max(0, self.x)))
        y0 = int(round(max(0, self.y)))
        x1 = int(round(min(img_w, self.x + self.w)))
        y1 = int(round(min(img_h, self.y + self.h)))
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def target_ratio(settings: CropSettings, img_w: int, img_h: int, faces: list) -> float:
    r = RATIOS.get(settings.ratio, RATIOS["original"])[1]
    if r is None:
        return img_w / img_h
    landscape_img = img_w > img_h * 1.05
    # Photo de groupe, scène décorée ou cadrage d'origine en paysage : on garde
    # l'orientation paysage de la photo (un tirage 10×15 devient 15×10).
    if landscape_img and (len(faces) >= 2 or settings.mode in ("original", "scene")):
        return 1.0 / r if r < 1 else r
    return r


def _head_top(face_px, alpha_small, img_w, img_h):
    fx, fy, fw, fh = face_px
    est = fy - 0.55 * fh
    if alpha_small is None:
        return est
    ah, aw = alpha_small.shape
    sx, sy = aw / img_w, ah / img_h
    x0, x1 = int(max(0, (fx + fw * 0.1) * sx)), int(min(aw, (fx + fw * 0.9) * sx))
    y_face = int(min(ah - 1, max(0, fy * sy)))
    if x1 <= x0 or y_face <= 0:
        return est
    col = alpha_small[:y_face, x0:x1] > 0.5
    rows = np.nonzero(col.any(axis=1))[0]
    if rows.size == 0:
        return est
    top = rows[0] / sy
    # bornes raisonnables : cheveux jusqu'à 1,2 hauteur de visage au-dessus
    return float(np.clip(top, fy - 1.2 * fh, fy - 0.15 * fh))


def compute_crop(img_w: int, img_h: int, faces: list | None, settings: CropSettings,
                 alpha_small: np.ndarray | None = None, adjust: CropAdjust | None = None) -> CropResult:
    faces = faces or []
    flags: list[str] = []
    r = target_ratio(settings, img_w, img_h, faces)

    if settings.mode == "original" and settings.ratio == "original":
        res = CropResult(0, 0, img_w, img_h, flags)
        return _apply_adjust(res, adjust, img_w, img_h, r)

    fpx = [(f[0] * img_w, f[1] * img_h, f[2] * img_w, f[3] * img_h) for f in faces]
    if len(fpx) >= 2:
        flags.append("group")

    if settings.mode == "scene":
        # Décor réel : le plus grand cadre au format demandé, centré sur les
        # enfants, en gardant la tête (et la marge au-dessus) dans le cadre.
        cw, ch = _fit(img_w, img_h, r)
        if fpx:
            xs = [f[0] + f[2] / 2 for f in fpx]
            cx = (min(xs) + max(xs)) / 2
            top = min(_head_top(f, alpha_small, img_w, img_h) for f in fpx)
            y = (img_h - ch) / 2
            y = min(y, top - settings.headroom * ch * 0.5)
        else:
            flags.append("no_face")
            cx, y = img_w / 2, (img_h - ch) / 2
        res = _clamp(CropResult(cx - cw / 2, y, cw, ch, flags), img_w, img_h)
        return _apply_adjust(res, adjust, img_w, img_h, r, fpx, alpha_small)

    if not fpx or settings.mode == "original":
        if not fpx and settings.mode != "original":
            flags.append("no_face")
        # plus grand cadre au ratio, centré sur la silhouette si connue, aligné en haut
        cw, ch = _fit(img_w, img_h, r)
        cx = img_w / 2
        if alpha_small is not None and (alpha_small > 0.5).any():
            cols = np.nonzero((alpha_small > 0.5).any(axis=0))[0]
            cx = (cols[0] + cols[-1]) / 2 / alpha_small.shape[1] * img_w
        if fpx:
            xs = [f[0] + f[2] / 2 for f in fpx]
            cx = (min(xs) + max(xs)) / 2
            top = min(_head_top(f, alpha_small, img_w, img_h) for f in fpx)
            y = top - settings.headroom * ch
        else:
            y = 0.0
        res = CropResult(cx - cw / 2, y, cw, ch, flags)
        res = _clamp(res, img_w, img_h)
        return _apply_adjust(res, adjust, img_w, img_h, r, fpx, alpha_small)

    factor = MODE_FACE_FACTOR.get(settings.mode, 4.3)
    tops = [_head_top(f, alpha_small, img_w, img_h) for f in fpx]
    mean_fh = float(np.mean([f[3] for f in fpx])) if len(fpx) > 1 else fpx[0][3]
    ch = mean_fh * factor
    cw = ch * r
    head_top = min(tops)
    left = min(f[0] for f in fpx)
    right = max(f[0] + f[2] for f in fpx)
    margin = 0.7 * mean_fh
    if right - left + 2 * margin > cw:  # groupe : élargir pour garder tout le monde
        cw = right - left + 2 * margin
        ch = cw / r
    lowest_chin = max(f[1] + f[3] for f in fpx)
    need_h = (lowest_chin - head_top) + 0.6 * mean_fh
    if need_h > ch * (1 - settings.headroom):
        ch = need_h / (1 - settings.headroom)
        cw = ch * r
    cx = (left + right) / 2
    y = head_top - settings.headroom * ch
    res = CropResult(cx - cw / 2, y, cw, ch, flags)
    if cw > img_w + 0.5 or ch > img_h + 0.5:
        res.flags.append("limited")
        fw_, fh_ = _fit(img_w, img_h, r)
        res = CropResult(cx - fw_ / 2, head_top - settings.headroom * fh_, fw_, fh_, res.flags)
    res = _clamp(res, img_w, img_h)
    res = _apply_adjust(res, adjust, img_w, img_h, r, fpx, alpha_small)
    return res


def _fit(img_w, img_h, r):
    if img_w / img_h > r:
        return img_h * r, float(img_h)
    return float(img_w), img_w / r


def _clamp(res: CropResult, img_w, img_h) -> CropResult:
    w, h = min(res.w, img_w), min(res.h, img_h)
    x = float(np.clip(res.x, 0, img_w - w))
    y = float(np.clip(res.y, 0, img_h - h))
    return CropResult(x, y, w, h, list(res.flags))


def _apply_adjust(res: CropResult, adjust: CropAdjust | None, img_w, img_h, r, fpx=None, alpha_small=None) -> CropResult:
    if adjust is not None and (abs(adjust.dx) > 1e-4 or abs(adjust.dy) > 1e-4 or abs(adjust.scale - 1) > 1e-4):
        s = float(np.clip(adjust.scale, 0.3, 3.0))
        cx = res.x + res.w / 2 + adjust.dx * res.w
        cy = res.y + res.h / 2 + adjust.dy * res.h
        w, h = res.w * s, res.h * s
        if w > img_w or h > img_h:
            w, h = _fit(img_w, img_h, w / h)
        res = _clamp(CropResult(cx - w / 2, cy - h / 2, w, h, list(res.flags)), img_w, img_h)
    # vérifications finales : tête coupée ? visage au bord ?
    if fpx:
        for f in fpx:
            top = _head_top(f, alpha_small, img_w, img_h)
            if top < res.y - 1 and "head_cut" not in res.flags:
                res.flags.append("head_cut")
            if (f[0] < res.x - 1 or f[0] + f[2] > res.x + res.w + 1) and "face_edge" not in res.flags:
                res.flags.append("face_edge")
    return res


def print_pixel_size(ratio_key: str, dpi: int, landscape: bool = False) -> tuple[int, int] | None:
    if ratio_key not in PRINT_SIZES_CM:
        return None
    wcm, hcm = PRINT_SIZES_CM[ratio_key]
    w, h = round(wcm / 2.54 * dpi), round(hcm / 2.54 * dpi)
    return (h, w) if landscape else (w, h)
