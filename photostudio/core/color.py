"""Conversions colorimétriques en précision flottante.

Toutes les images internes sont des tableaux ``float32`` de forme (H, W, 3),
valeurs RGB *linéaires* (primaires sRGB / Rec.709, illuminant D65).
Les valeurs peuvent dépasser 1.0 pendant le traitement (hautes lumières
récupérables) ; l'écrêtage n'a lieu qu'à l'encodage final.
"""
from __future__ import annotations

import cv2
import numpy as np

# Coefficients de luminance Rec.709 (espace linéaire)
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


# Les grandes images sont traitées par bandes de lignes : les temporaires de
# NumPy restent petits (mémoire maximale bornée, important sur 8 Go de RAM).
BLOCK_PIXELS = 1 << 20


def blockwise(func, x: np.ndarray, out_channels: int | None = None) -> np.ndarray:
    """Applique une fonction *pixel à pixel* par bandes de lignes."""
    if x.ndim < 2 or x.shape[0] * (x.shape[1] if x.ndim > 1 else 1) <= BLOCK_PIXELS:
        return func(x)
    rows = max(1, BLOCK_PIXELS // max(1, x.shape[1]))
    first = func(x[:rows])
    out = np.empty((x.shape[0],) + first.shape[1:], dtype=first.dtype)
    out[:rows] = first
    for r in range(rows, x.shape[0], rows):
        out[r:r + rows] = func(x[r:r + rows])
    return out


def _s2l(x):
    a = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    lo = a * np.float32(1 / 12.92)
    hi = np.power((a + np.float32(0.055)) / np.float32(1.055), np.float32(2.4))
    return np.where(a <= 0.04045, lo, hi).astype(np.float32, copy=False)


def _l2s(x):
    a = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    lo = a * np.float32(12.92)
    hi = np.float32(1.055) * np.power(a, np.float32(1 / 2.4)) - np.float32(0.055)
    return np.where(a <= 0.0031308, lo, hi).astype(np.float32, copy=False)


_LUT8 = _s2l(np.arange(256, dtype=np.float32) / 255.0)
_LUT16: np.ndarray | None = None


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.uint8:  # table de correspondance : rapide et sans temporaire
        return _LUT8[x]
    if x.dtype == np.uint16:
        global _LUT16
        if _LUT16 is None:
            _LUT16 = _s2l(np.arange(65536, dtype=np.float32) / 65535.0)
        return _LUT16[x]
    return blockwise(_s2l, x)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return blockwise(_l2s, np.asarray(x))


def max3(rgb: np.ndarray) -> np.ndarray:
    """max(R, G, B) par pixel (bien plus rapide que ``rgb.max(axis=2)``)."""
    return np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])


def min3(rgb: np.ndarray) -> np.ndarray:
    return np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])


def _mat3(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Produit matriciel par pixel ; ``cv2.transform`` est ~5x plus rapide que numpy."""
    if x.ndim == 3 and x.shape[2] == 3:
        return cv2.transform(np.ascontiguousarray(x, dtype=np.float32), m)
    return (x @ m.T).astype(np.float32)


def luminance(rgb_lin: np.ndarray) -> np.ndarray:
    if rgb_lin.ndim == 3 and rgb_lin.shape[2] == 3:
        out = cv2.transform(np.ascontiguousarray(rgb_lin, dtype=np.float32), LUMA[None, :])
        return out if out.ndim == 2 else out[..., 0]
    return (rgb_lin @ LUMA).astype(np.float32)


# --- Oklab (Björn Ottosson, domaine public) : espace perceptif uniforme
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32)
_M1_INV = np.linalg.inv(_M1).astype(np.float32)
_M2_INV = np.linalg.inv(_M2).astype(np.float32)


def _to_oklab(rgb):
    lms = _mat3(np.maximum(rgb, 0.0), _M1)
    np.cbrt(lms, out=lms)
    return _mat3(lms, _M2)


def _from_oklab(lab):
    lms_ = _mat3(lab, _M2_INV)
    lms_ *= lms_ * lms_
    return _mat3(lms_, _M1_INV)


def linear_to_oklab(rgb: np.ndarray) -> np.ndarray:
    return blockwise(_to_oklab, rgb)


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    return blockwise(_from_oklab, lab)


def oklab_chroma_hue(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = lab[..., 1], lab[..., 2]
    return np.hypot(a, b), np.arctan2(b, a)


def kelvin_to_rgb_gains(delta: float) -> np.ndarray:
    """Gains multiplicatifs pour un décalage de température normalisé.

    ``delta`` est dans [-1, 1] : positif = plus chaud (jaune/orange),
    négatif = plus froid (bleu). L'amplitude ±1 correspond environ à
    ±1500 K autour de 5500 K. Les gains sont normalisés à luminance constante.
    """
    d = float(np.clip(delta, -1.5, 1.5))
    g = np.array([np.exp(0.18 * d), 1.0, np.exp(-0.30 * d)], dtype=np.float32)
    return g / float(g @ LUMA)


def tint_to_rgb_gains(delta: float) -> np.ndarray:
    """Décalage de teinte : positif = magenta, négatif = vert."""
    d = float(np.clip(delta, -1.5, 1.5))
    g = np.array([np.exp(0.06 * d), np.exp(-0.14 * d), np.exp(0.06 * d)], dtype=np.float32)
    return g / float(g @ LUMA)


def skin_likelihood(rgb_lin: np.ndarray, lab: np.ndarray | None = None) -> np.ndarray:
    """Probabilité douce (0..1) qu'un pixel soit un ton chair.

    Basé sur la teinte et la chroma Oklab ; couvre toutes les carnations
    (claires à très foncées) car la luminance n'est presque pas utilisée.
    Sert uniquement à *protéger* la peau des corrections fortes.
    """
    if lab is None:
        lab = linear_to_oklab(rgb_lin)
    L = lab[..., 0]
    c, h = oklab_chroma_hue(lab)
    hue_deg = np.degrees(h)
    # Les tons chair se situent environ entre 20° et 95° de teinte Oklab.
    center, half = 55.0, 42.0
    dh = np.abs(hue_deg - center)
    w_h = np.clip(1.0 - (dh - half * 0.55) / (half * 0.45), 0.0, 1.0)
    w_c = np.clip((c - 0.015) / 0.02, 0.0, 1.0) * np.clip((0.20 - c) / 0.05, 0.0, 1.0)
    w_l = np.clip((L - 0.18) / 0.08, 0.0, 1.0) * np.clip((0.97 - L) / 0.05, 0.0, 1.0)
    return (w_h * w_c * w_l).astype(np.float32)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def skin_map(rgb_lin: np.ndarray, lab: np.ndarray | None = None, max_side: int = 900) -> np.ndarray:
    """Probabilité de peau, calculée à résolution réduite puis agrandie
    (la protection des tons chair n'a pas besoin d'une précision au pixel)."""
    h, w = rgb_lin.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return skin_likelihood(rgb_lin, lab)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    small = cv2.resize(rgb_lin, size, interpolation=cv2.INTER_AREA)
    return cv2.resize(skin_likelihood(small), (w, h), interpolation=cv2.INTER_LINEAR)
