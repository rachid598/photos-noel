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


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def estimate_white_balance(rgb: np.ndarray, weight: np.ndarray, skin: np.ndarray) -> tuple[float, float]:
    """Estimation itérative de l'illuminant à partir des pixels quasi neutres.

    À chaque passe, l'image est corrigée par l'estimation courante, puis les
    pixels redevenus peu saturés (gris, blancs, noirs neutres du sujet et du
    décor) servent à affiner l'estimation : une forte dominante tungstène est
    ainsi corrigée, alors qu'un pull coloré ou un fond vert ne sont jamais pris
    pour une dominante. Médiane pondérée (robuste), tons chair, zones sombres
    et écrêtées exclus. La correction est réduite lorsque deux estimateurs
    indépendants (pixels gris / gray-edge) se contredisent.

    Retourne les log-gains (log r/g, log b/g) à appliquer.
    """
    eps = 1e-4
    mx = max3(rgb)
    L = luminance(rgb)
    # la peau est ré-évaluée à chaque passe sur l'image corrigée : sous une
    # forte dominante orangée, presque tout « ressemble » à de la peau
    base = (weight > 0.5) & (mx < 0.92) & (L > 0.03)
    n_base = int(base.sum())
    if n_base < 300:
        return 0.0, 0.0
    px0 = rgb[base] + eps
    gx = np.abs(cv2.Sobel(rgb, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(rgb, cv2.CV_32F, 0, 1, ksize=3))
    gx0 = gx[base] + eps
    gu = gv = 0.0
    est_gray = est_edge = (0.0, 0.0)
    frac = 0.0
    for thr in (0.6, 0.45, 0.35):
        gains = np.array([np.exp(gu), 1.0, np.exp(gv)], np.float32)
        px = px0 * gains
        sat = (px.max(axis=1) - px.min(axis=1)) / (px.max(axis=1) + eps)
        cand = (sat < thr) & (skin_likelihood(px / max(float(np.percentile(px, 99)), 1e-3)) < 0.3)
        frac = float(cand.mean())
        if cand.sum() < 100:
            break
        w = 1.0 - sat[cand] / thr
        u = np.log(px[cand, 0] / px[cand, 1])
        v = np.log(px[cand, 2] / px[cand, 1])
        est_gray = (_wmedian(u, w), _wmedian(v, w))
        e = (gx0[cand] * gains).mean(axis=0)
        est_edge = (float(np.log(e[0] / e[1])), float(np.log(e[2] / e[1])))
        gu -= 0.7 * est_gray[0] + 0.3 * est_edge[0]
        gv -= 0.7 * est_gray[1] + 0.3 * est_edge[1]
    confidence = float(np.clip(frac / 0.12, 0.0, 1.0))
    # désaccord entre estimateurs (mesuré sur l'image corrigée par l'estimation initiale)
    dis = float(np.hypot(est_gray[0] - est_edge[0], est_gray[1] - est_edge[1]))
    agreement = float(np.clip(1.0 - (dis - 0.05) / 0.25, 0.35, 1.0))
    gu, gv = gu * confidence * agreement, gv * confidence * agreement
    mag = float(np.hypot(gu, gv))
    lim = 0.5
    if mag > lim:
        gu, gv = gu * lim / mag, gv * lim / mag
    return float(gu), float(gv)


FACE_HUE_RANGE = (15.0, 75.0)  # teinte Oklab des visages (P3M : p5-p95 = 20°-67°)


def _face_hue(rgb: np.ndarray, gains: np.ndarray) -> float | None:
    px = rgb.reshape(-1, 3) * gains
    lab = linear_to_oklab(px)
    a, b = float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))
    if np.hypot(a, b) < 0.008:  # visage quasi gris : teinte non significative
        return None
    return float(np.degrees(np.arctan2(b, a)))


def face_cast_correction(img: np.ndarray, face: list, gu: float, gv: float) -> tuple[float, float]:
    """Garde-fou fondé sur la TEINTE du visage (jamais sa clarté ni sa
    saturation, qui dépendent de la carnation) : si, après la balance des
    blancs estimée, la teinte de la peau sort de la plage observée sur des
    portraits réels (dominante verte, magenta ou bleue marquée), on applique
    la plus petite correction supplémentaire qui la ramène à la limite."""
    h, w = img.shape[:2]
    x, y, fw, fh = face[:4]
    x0, x1 = int((x + fw * 0.25) * w), int((x + fw * 0.75) * w)
    y0, y1 = int((y + fh * 0.35) * h), int((y + fh * 0.75) * h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return gu, gv
    region = img[y0:y1, x0:x1]
    lo, hi = FACE_HUE_RANGE
    hue = _face_hue(region, np.array([np.exp(gu), 1, np.exp(gv)], np.float32))
    if hue is None or lo <= hue <= hi:
        return gu, gv
    target = hi if hue > hi else lo
    best = (abs(hue - target), 0.0, 0.0)
    for du in np.arange(-0.4, 0.41, 0.05):
        for dv in np.arange(-0.4, 0.41, 0.05):
            hh = _face_hue(region, np.array([np.exp(gu + du), 1, np.exp(gv + dv)], np.float32))
            if hh is None:
                continue
            err = max(0.0, lo - hh, hh - hi) + 25.0 * float(np.hypot(du, dv))  # plus petite correction
            if err < best[0]:
                best = (err, float(du), float(dv))
    du, dv = best[1], best[2]
    m = float(np.hypot(du, dv))
    if m > 0.25:
        du, dv = du * 0.25 / m, dv * 0.25 / m
    return gu + du, gv + dv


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
    ev = ev_key
    if ev > 0:
        # on n'éclaircit que dans la marge réelle des hautes lumières, et
        # prudemment si l'image a déjà des clairs bien placés (low-key voulu)
        ev = min(ev, max(0.0, float(np.log2(0.85 / max(p995, 1e-3)))))
        if p995 > 0.5:
            ev *= 0.5
    else:
        # on n'assombrit qu'en présence de hautes lumières brûlées : une photo
        # claire (fond blanc, high-key) sans écrêtage est un choix légitime
        clipped = res.clip_high > 0.004
        ev = max(ev, float(np.log2(0.95 / max(p995, 1e-3)))) if clipped else max(ev, -0.1)
    if face_luma is not None and face_luma > 1e-4:
        # garde-fous uniquement : la peau ne doit pas être brûlée...
        ev = min(ev, float(np.log2(0.62 / face_luma)))
        # ...ni rester enfouie dans les noirs (seuil volontairement très bas :
        # les peaux foncées correctement exposées se situent vers 0.03-0.06
        # et ne doivent pas être éclaircies)
        ev = max(ev, float(np.log2(0.018 / face_luma)))
    res.exposure_ev = float(np.clip(ev, -1.5, 2.0))

    gu, gv = estimate_white_balance(img, weight, skin)
    if faces:
        gu, gv = face_cast_correction(img, faces[0], gu, gv)
    mag = float(np.hypot(gu, gv))
    if mag > 0.5:
        gu, gv = gu * 0.5 / mag, gv * 0.5 / mag
    res.wb_log_gains = [gu, gv]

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
