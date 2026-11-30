"""Reproduction du style photographique d'une image de référence.

Approche retenue (après étude, voir docs/style-reference.md) : transfert
*statistique et borné* de la tonalité et de l'étalonnage couleur, et non un
transfert de style neuronal :

- tonalité : correspondance des percentiles de luminance perceptive (Oklab L)
  par une courbe monotone dont la pente est bornée (ni inversion, ni
  écrasement des tons) ;
- couleur : décalage moyen a/b par zone (ombres, tons moyens, hautes
  lumières), borné, comme un étalonnage « split-toning » ;
- saturation : rapport des chromas médianes, borné entre 0,7 et 1,3 ;
- les tons chair ne reçoivent que 40 % des décalages de couleur ;
- aucune opération géométrique : la morphologie et l'identité du sujet ne
  peuvent pas être modifiées.

La « signature » d'une référence est un petit dictionnaire JSON enregistré
dans un style (preset) : l'image de référence elle-même n'est pas conservée.
"""
from __future__ import annotations

import numpy as np

from .color import linear_to_oklab, oklab_to_linear, skin_map
from .filters import resize_max
from .tone import monotone_curve

PCTS = [1, 5, 15, 30, 50, 70, 85, 95, 99]
ZONES = ((0.0, 0.35), (0.35, 0.7), (0.7, 1.01))


def _zone_stats(lab: np.ndarray, weight: np.ndarray | None = None) -> list[list[float]]:
    L = lab[..., 0].ravel()
    a, b = lab[..., 1].ravel(), lab[..., 2].ravel()
    w = np.ones_like(L) if weight is None else weight.ravel()
    out = []
    for lo, hi in ZONES:
        m = (L >= lo) & (L < hi)
        ww = w * m
        s = ww.sum()
        out.append([float((a * ww).sum() / s), float((b * ww).sum() / s)] if s > 50 else [0.0, 0.0])
    return out


def style_signature(rgb_lin: np.ndarray) -> dict:
    """Résumé statistique du style d'une image (linéaire, n'importe quelle taille)."""
    img = resize_max(rgb_lin, 768)
    lab = linear_to_oklab(img)
    L = lab[..., 0]
    c = np.hypot(lab[..., 1], lab[..., 2])
    skin = skin_map(img)
    nonskin = 1.0 - np.clip(skin * 1.5, 0, 1)
    return {
        "version": 1,
        "L_pct": [float(np.percentile(L, p)) for p in PCTS],
        "zones_ab": _zone_stats(lab, nonskin),
        "chroma_med": float(np.median(c)),
    }


def apply_style(rgb_lin: np.ndarray, sig: dict, strength: float = 1.0) -> np.ndarray:
    if not sig or strength <= 0:
        return rgb_lin
    s = float(np.clip(strength, 0, 1))
    lab = linear_to_oklab(rgb_lin)
    small = resize_max(lab, 768)
    L = lab[..., 0]
    # --- tonalité : percentiles source -> référence, pente bornée
    src = np.array([np.percentile(small[..., 0], p) for p in PCTS])
    ref = np.array(sig["L_pct"], dtype=np.float64)
    tgt = src + (ref - src) * s * 0.8
    xs = np.concatenate([[0.0], src, [1.0]])
    ys = np.concatenate([[0.0], tgt, [1.0]])
    xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-6)
    ys = np.clip(ys, 0, 1)
    for i in range(1, len(ys)):  # pente bornée entre 0,6 et 1,6
        dx = xs[i] - xs[i - 1]
        ys[i] = np.clip(ys[i], ys[i - 1] + 0.6 * dx, ys[i - 1] + 1.6 * dx)
    ys = np.clip(ys, 0, 1)
    lut = monotone_curve(list(np.clip(xs, 0, 1)), list(ys), 2048)
    Ln = np.interp(np.clip(L, 0, 1), np.linspace(0, 1, len(lut)), lut).astype(np.float32)
    # --- couleur par zone (sur la luminance d'origine), peau protégée
    skin = skin_map(rgb_lin)
    k = (1.0 - 0.6 * skin) * s
    src_z = _zone_stats(small, 1.0 - np.clip(skin_map(oklab_to_linear(small)) * 1.5, 0, 1))
    da = np.zeros_like(L)
    db = np.zeros_like(L)
    centers = [0.2, 0.52, 0.85]
    wsum = np.zeros_like(L)
    for (ra, rb), (sa, sb), cz in zip(sig["zones_ab"], src_z, centers):
        w = np.exp(-((L - cz) / 0.2) ** 2)
        da += w * float(np.clip(ra - sa, -0.03, 0.03))
        db += w * float(np.clip(rb - sb, -0.03, 0.03))
        wsum += w
    lab[..., 1] += da / np.maximum(wsum, 1e-6) * k
    lab[..., 2] += db / np.maximum(wsum, 1e-6) * k
    # --- saturation
    c_src = float(np.median(np.hypot(small[..., 1], small[..., 2]))) + 1e-4
    ratio = float(np.clip(sig.get("chroma_med", c_src) / c_src, 0.7, 1.3))
    f = 1.0 + (ratio - 1.0) * k
    lab[..., 1] *= f
    lab[..., 2] *= f
    lab[..., 0] = Ln
    return np.clip(oklab_to_linear(lab), 0, None).astype(np.float32)
