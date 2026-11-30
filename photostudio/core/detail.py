"""Détails : réduction du bruit, netteté adaptative, microcontraste.

Ces opérations travaillent sur la composante L d'Oklab (luminance perceptive)
et les composantes a/b (chrominance), séparément. La texture de peau est
conservée : aucun lissage de type « beauté ».
"""
from __future__ import annotations

import cv2
import numpy as np

from .filters import gaussian, guided_filter_gray


def denoise_lab(lab: np.ndarray, luma: float, chroma: float, noise_sigma: float) -> np.ndarray:
    """Réduction du bruit adaptative.

    ``luma`` / ``chroma`` : intensités 0..1 voulues par le preset ; elles sont
    modulées par le bruit estimé (une image propre n'est presque pas filtrée).
    """
    if luma <= 0 and chroma <= 0:
        return lab
    out = lab.copy()
    L = lab[..., 0]
    h, w = L.shape
    scale = max(h, w) / 2000.0
    # facteur d'adaptation : 0 pour sigma < 0.004, 1 pour sigma >= 0.02
    k = float(np.clip((noise_sigma - 0.004) / 0.016, 0.0, 1.0))
    if chroma > 0:
        kc = chroma * (0.35 + 0.65 * k)
        r = max(2, int(4 * scale))
        for c in (1, 2):
            sm = guided_filter_gray(L, lab[..., c], r, eps=0.002, subsample=2)
            out[..., c] = lab[..., c] * (1 - kc) + sm * kc
    if luma > 0 and k > 0:
        kl = luma * k * 0.6
        if kl > 0.01:
            d = max(3, int(5 * scale)) | 1
            Lb = cv2.bilateralFilter(L.astype(np.float32), d, sigmaColor=max(0.01, noise_sigma * 3.0),
                                     sigmaSpace=d / 2.0)
            out[..., 0] = L * (1 - kl) + Lb * kl
    return out


def microcontrast(L: np.ndarray, amount: float, weight: np.ndarray | None = None) -> np.ndarray:
    """Contraste local à grand rayon, limité aux tons moyens (sans halo)."""
    if amount <= 0:
        return L
    h, w = L.shape
    r = max(4, int(0.012 * max(h, w)))
    base = guided_filter_gray(L, L, r, eps=0.004, subsample=4)
    detail = L - base
    mid = np.clip(1.0 - np.abs(L - 0.55) / 0.45, 0, 1)
    k = amount * 0.9 * mid
    if weight is not None:
        k = k * weight
    return L + detail * k


def sharpen(L: np.ndarray, amount: float, radius: float, noise_sigma: float,
            weight: np.ndarray | None = None) -> np.ndarray:
    """Accentuation adaptative avec anti-halo.

    - seuil proportionnel au bruit (le grain n'est pas accentué) ;
    - le dépassement est borné par le min/max local (pas de liseré blanc/noir).
    """
    if amount <= 0:
        return L
    blur = gaussian(L, max(0.4, radius))
    detail = L - blur
    thr = max(0.002, noise_sigma * 1.5)
    mag = np.abs(detail)
    soft = np.clip((mag - thr) / (thr + 1e-6), 0, 1)
    k = amount * soft
    if weight is not None:
        k = k * weight
    out = L + detail * k
    ks = max(3, int(round(radius * 2)) | 1)
    kernel = np.ones((ks, ks), np.uint8)
    lmax = cv2.dilate(L, kernel)
    lmin = cv2.erode(L, kernel)
    over = 0.015
    return np.clip(out, lmin - over, lmax + over)


def clamp_local(L: np.ndarray, ref: np.ndarray, radius: float, over: float = 0.012) -> np.ndarray:
    """Borne L à l'enveloppe min/max locale de ``ref`` (supprime halos et liserés)."""
    ks = max(3, int(round(radius * 2.5)) | 1)
    kernel = np.ones((ks, ks), np.uint8)
    return np.clip(L, cv2.erode(ref, kernel) - over, cv2.dilate(ref, kernel) + over)


def vignette(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Vignettage doux (assombrissement progressif des bords)."""
    if amount <= 0:
        return rgb
    h, w = rgb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w / 2) / (w / 2)
    ny = (yy - h / 2) / (h / 2)
    d = np.sqrt(nx * nx * 0.8 + ny * ny * 1.0) / np.sqrt(1.8)
    fall = np.clip((d - 0.35) / 0.65, 0, 1) ** 2
    g = (1.0 - amount * 0.55 * fall).astype(np.float32)
    return rgb * g[..., None]
