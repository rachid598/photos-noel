"""Analyse individuelle d'une photographie avant correction.

L'analyse est faite sur une version réduite (≈ 768 px) : elle est rapide et
indépendante de la résolution. Le résultat est sérialisable en JSON et mis en
cache dans le projet.

Principe important pour l'équité des carnations : l'exposition n'est jamais
calculée pour amener la peau vers une luminance « cible ». La luminance du
visage sert uniquement de garde-fou (éviter d'écrêter ou d'écraser la peau).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .color import LUMA, linear_to_oklab, luminance, max3, min3, oklab_chroma_hue, skin_likelihood
from .filters import estimate_noise_sigma, resize_max, sharpness_metric

ANALYSIS_SIZE = 768


@dataclass
class Analysis:
    exposure_ev: float = 0.0  # correction d'exposition suggérée (IL)
    wb_log_gains: list[float] = field(default_factory=lambda: [0.0, 0.0])  # log(r/g), log(b/g)
    key: float = 0.18  # luminance moyenne géométrique
    p01: float = 0.0
    p50: float = 0.18
    p99: float = 1.0
    p995: float = 1.0
    contrast: float = 1.0  # écart-type de log2(L)
    clip_high: float = 0.0  # fraction de pixels écrêtés
    clip_low: float = 0.0
    noise_sigma: float = 0.0
    sharpness: float = 0.0
    face_sharpness: float | None = None
    face_luma: float | None = None
    skin_fraction: float = 0.0
    chroma_median: float = 0.05
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Analysis":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @property
    def wb_gains(self) -> np.ndarray:
        lr, lb = self.wb_log_gains
        g = np.array([np.exp(lr), 1.0, np.exp(lb)], dtype=np.float32)
        return g / float(g @ LUMA)


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return [float(np.percentile(values, q * 100)) for q in qs]
    cw /= cw[-1]
    return [float(np.interp(q, cw, v)) for q in qs]


def estimate_white_balance(rgb: np.ndarray, weight: np.ndarray, skin: np.ndarray) -> tuple[float, float]:
    """Estimation de l'illuminant à partir des pixels quasi neutres du sujet.

    - seuls les pixels peu saturés sont candidats (un pull bleu ou un fond vert
      ne sont pas pris pour une dominante) ;
    - tons chair, zones écrêtées et très sombres exclus ;
    - combinaison « pixels gris » + « gray edge » ;
    - la correction est pondérée par la confiance (proportion de pixels
      neutres) puis bornée : on préfère sous-corriger que créer une dominante.

    Retourne les log-gains (log r/g, log b/g) à appliquer.
    """
    eps = 1e-4
    mx = max3(rgb)
    mn = min3(rgb)
    L = luminance(rgb)
    sat = (mx - mn) / (mx + eps)
    base = (weight > 0.5) & (skin < 0.3) & (mx < 0.92) & (L > 0.015)
    cand = base & (sat < 0.45)
    n_base = int(base.sum())
    n_cand = int(cand.sum())
    if n_base < 200 or n_cand < 100:
        return 0.0, 0.0
    confidence = float(np.clip((n_cand / n_base) / 0.12, 0.0, 1.0))
    px = rgb[cand] + eps
    u = np.log(px[:, 0] / px[:, 1])
    v = np.log(px[:, 2] / px[:, 1])
    cu, cv_ = float(np.median(u)), float(np.median(v))
    for sigma in (0.3, 0.18, 0.12):
        d2 = (u - cu) ** 2 + (v - cv_) ** 2
        w = np.exp(-d2 / (2 * sigma * sigma)) * np.exp(-np.hypot(u, v) / 0.5)
        sw = w.sum() + 1e-9
        cu, cv_ = float((w * u).sum() / sw), float((w * v).sum() / sw)
    gx = np.abs(cv2.Sobel(rgb, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(rgb, cv2.CV_32F, 0, 1, ksize=3))
    e = gx[cand].mean(axis=0) + eps
    eu, ev = float(np.log(e[0] / e[1])), float(np.log(e[2] / e[1]))
    gu = -(0.65 * cu + 0.35 * eu) * confidence
    gv = -(0.65 * cv_ + 0.35 * ev) * confidence
    mag = float(np.hypot(gu, gv))
    lim = 0.35
    if mag > lim:
        gu, gv = gu * lim / mag, gv * lim / mag
    return float(gu), float(gv)


def analyze(rgb_lin: np.ndarray, subject_alpha: np.ndarray | None = None,
            faces: list[list[float]] | None = None) -> Analysis:
    """Analyse une image linéaire (toute taille ; réduite en interne)."""
    img = resize_max(rgb_lin, ANALYSIS_SIZE)
    h, w = img.shape[:2]
    if subject_alpha is not None:
        a = cv2.resize(subject_alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        weight = 0.15 + 0.85 * a
    else:
        a = None
        weight = np.ones((h, w), np.float32)
    L = luminance(img)
    mx = max3(img)
    res = Analysis(width=rgb_lin.shape[1], height=rgb_lin.shape[0])
    res.clip_high = float(((mx >= 0.985) * weight).sum() / weight.sum())
    res.clip_low = float(((L <= 0.002) * weight).sum() / weight.sum())

    flatL = L.ravel()
    fw = weight.ravel()
    p01, p50, p99, p995 = _weighted_percentile(flatL, fw, [0.01, 0.5, 0.99, 0.995])
    res.p01, res.p50, res.p99, res.p995 = p01, p50, p99, p995
    logL = np.log2(np.clip(L, 1e-4, None))
    skin = skin_likelihood(img)
    lw = fw * (flatL < 0.98)
    if lw.sum() <= 0:
        lw = fw
    mean_log = float((logL.ravel() * lw).sum() / lw.sum())
    res.contrast = float(np.sqrt(((logL.ravel() - mean_log) ** 2 * lw).sum() / lw.sum()))
    # La clé d'exposition ignore la peau : la carnation est une propriété de la
    # personne, pas un indice d'exposition (équité entre les carnations).
    kw = lw * (1.0 - np.clip(skin.ravel() * 1.5, 0, 1))
    if kw.sum() > lw.sum() * 0.2:
        mean_log = float((logL.ravel() * kw).sum() / kw.sum())
    res.key = float(2 ** mean_log)

    res.skin_fraction = float((skin * (a if a is not None else 1.0)).mean())

    # --- Visage (garde-fou uniquement)
    face_luma = None
    face_region = None
    if faces:
        fx, fy, fw_, fh = faces[0][:4]  # coordonnées normalisées
        x0, y0 = int(max(0, fx * w)), int(max(0, fy * h))
        x1, y1 = int(min(w, (fx + fw_) * w)), int(min(h, (fy + fh) * h))
        if x1 - x0 > 4 and y1 - y0 > 4:
            face_region = (x0, y0, x1, y1)
            fl = L[y0:y1, x0:x1]
            fs = skin[y0:y1, x0:x1]
            if fs.sum() > 10:
                face_luma = float((fl * fs).sum() / fs.sum())
            else:
                face_luma = float(np.median(fl))
    res.face_luma = face_luma

    # --- Exposition.
    # 1) clé de scène (moyenne géométrique) : indication générale ;
    # 2) contrainte des hautes lumières : on n'éclaircit pas une photo dont
    #    les zones claires sont déjà proches du blanc (un pull foncé ou une
    #    peau foncée ne signifient PAS une sous-exposition) ;
    # 3) on n'assombrit pas une photo sans hautes lumières écrêtées.
    target_key = 0.12
    ev_key = float(np.log2(target_key / max(res.key, 1e-4))) * 0.75
    ev_hi = float(np.log2(0.88 / max(p995, 1e-3)))
    ev = ev_key
    if ev > 0:
        ev = min(ev, max(0.0, ev_hi + 0.15))
    elif p995 < 0.92 and p50 < 0.3:
        ev = max(ev, -0.15)
    if face_luma is not None and face_luma > 1e-4:
        # garde-fous uniquement : la peau ne doit pas être brûlée...
        ev = min(ev, float(np.log2(0.62 / face_luma)))
        # ...ni rester enfouie dans les noirs (seuil volontairement très bas :
        # les peaux foncées correctement exposées se situent vers 0.03-0.06
        # et ne doivent pas être éclaircies)
        ev = max(ev, float(np.log2(0.018 / face_luma)))
    res.exposure_ev = float(np.clip(ev, -1.5, 2.0))

    res.wb_log_gains = list(estimate_white_balance(img, weight, skin))

    gray = np.clip(L, 0, 1) ** (1 / 2.2)
    res.noise_sigma = estimate_noise_sigma(gray)
    res.sharpness = sharpness_metric(gray)
    if face_region is not None:
        x0, y0, x1, y1 = face_region
        res.face_sharpness = sharpness_metric(gray[y0:y1, x0:x1])

    lab = linear_to_oklab(img)
    c, _ = oklab_chroma_hue(lab)
    res.chroma_median = float(np.median(c[weight.reshape(c.shape) > 0.5])) if (weight > 0.5).any() else float(np.median(c))
    return res
