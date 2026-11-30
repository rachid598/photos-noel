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
    out = lab  # modifié en place (mémoire)
    L = lab[..., 0].copy()
    h, w = L.shape
    scale = max(h, w) / 2000.0
    # facteur d'adaptation : 0 pour sigma < 0.004, 1 pour sigma >= 0.02
    k = float(np.clip((noise_sigma - 0.004) / 0.016, 0.0, 1.0))
    if chroma > 0:
        kc = chroma * (0.35 + 0.65 * k)
        r = max(2, int(4 * scale))
        for c in (1, 2):
            sm = guided_filter_gray(L, lab[..., c], r, eps=0.002, subsample=2)
            out[..., c] = out[..., c] * (1 - kc) + sm * kc
    if luma > 0 and k > 0:
        kl = luma * k * 0.6
        if kl > 0.01:
            d = max(3, int(5 * scale)) | 1
            Lb = cv2.bilateralFilter(L.astype(np.float32), d, sigmaColor=max(0.01, noise_sigma * 3.0),
                                     sigmaSpace=d / 2.0)
            out[..., 0] = L * (1 - kl) + Lb * kl
    return out


def microcontrast(L: np.ndarray, amount: float, weight: np.ndarray | None = None) -> np.ndarray:
    """Contraste local à grand rayon, limité aux tons moyens (sans halo).
    Calculs en place : au plus trois cartes 2D simultanées."""
    if amount <= 0:
        return L
    h, w = L.shape
    r = max(4, int(0.012 * max(h, w)))
    detail = guided_filter_gray(L, L, r, eps=0.004, subsample=4)
    np.subtract(L, detail, out=detail)
    k = L - np.float32(0.55)
    np.abs(k, out=k)
    k *= np.float32(-1 / 0.45)
    k += np.float32(1.0)
    np.clip(k, 0, 1, out=k)
    k *= np.float32(amount * 0.9)
    if weight is not None:
        k *= weight
    detail *= k
    del k
    detail += L
    return detail


def sharpen(L: np.ndarray, amount: float, radius: float, noise_sigma: float,
            weight: np.ndarray | None = None) -> np.ndarray:
    """Accentuation adaptative avec anti-halo.

    - seuil proportionnel au bruit (le grain n'est pas accentué) ;
    - le dépassement est borné par le min/max local (pas de liseré blanc/noir).
    """
    if amount <= 0:
        return L
    detail = gaussian(L, max(0.4, radius))
    if detail is L:
        return L
    np.subtract(L, detail, out=detail)
    thr = np.float32(max(0.002, noise_sigma * 1.5))
    k = np.abs(detail)
    k -= thr
    k /= thr + np.float32(1e-6)
    np.clip(k, 0, 1, out=k)
    k *= np.float32(amount)
    if weight is not None:
        k *= weight
    k *= detail
    del detail
    k += L  # k contient maintenant l'image accentuée
    return clamp_local(k, L, radius / 1.25, over=0.015, out=k)


def clamp_local(L: np.ndarray, ref: np.ndarray, radius: float, over: float = 0.012,
                out: np.ndarray | None = None) -> np.ndarray:
    """Borne L à l'enveloppe min/max locale de ``ref`` (supprime halos et liserés)."""
    ks = max(3, int(round(radius * 2.5)) | 1)
    kernel = np.ones((ks, ks), np.uint8)
    out = L.copy() if out is None else out
    env = cv2.dilate(ref, kernel)
    env += np.float32(over)
    np.minimum(out, env, out=out)
    env = cv2.erode(ref, kernel, dst=env)
    env -= np.float32(over)
    np.maximum(out, env, out=out)
    return out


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
    out = rgb if rgb.flags.writeable else rgb.copy()
    for c in range(3):
        out[..., c] *= g
    return out
