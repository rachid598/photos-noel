"""Métriques objectives : précision du détourage et qualité de retouche.

Détourage (conventions de la littérature du matting, alpha dans [0, 1]) :
- SAD  : somme des écarts absolus / 1000 ;
- MSE  : erreur quadratique moyenne ;
- Grad : erreur de gradient (gaussienne σ = 1,4) / 1000 ;
- MAD contour : écart moyen dans la bande de transition de la vérité terrain
  (finesse des cheveux et des bords) ;
- IoU  : recouvrement des masques binarisés à 0,5.

Retouche (comparaison à une image de référence non dégradée) :
- ΔE00 moyen (CIEDE2000, perceptif) ;
- PSNR et SSIM sur la luminance.
"""
from __future__ import annotations

import cv2
import numpy as np


def matting_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = np.clip(pred.astype(np.float64), 0, 1)
    g = np.clip(gt.astype(np.float64), 0, 1)
    d = np.abs(p - g)
    gx = lambda a: np.hypot(*_grad(a))  # noqa: E731
    grad = float(((gx(p) - gx(g)) ** 2).sum() / 1000.0)
    trans = (g > 0.02) & (g < 0.98)
    k = max(3, int(max(g.shape) * 0.01)) | 1
    band = cv2.dilate(trans.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    P, G = p > 0.5, g > 0.5
    return {
        "sad": float(d.sum() / 1000.0),
        "mse": float((d ** 2).mean()),
        "mad": float(d.mean()),
        "grad": grad,
        "mad_contour": float(d[band].mean()) if band.any() else 0.0,
        "iou": float((P & G).sum() / max(1, (P | G).sum())),
    }


def _grad(a: np.ndarray):
    a = cv2.GaussianBlur(a, (0, 0), 1.4)
    return cv2.Sobel(a, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_64F, 0, 1, ksize=3)


def _srgb_to_lab(rgb8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab).astype(np.float64)


def delta_e2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 vectorisé (Sharma, Wu, Dalal 2005)."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm = (L1 + L2) / 2
    Cpm = (C1p + C2p) / 2
    hs = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2,
                                                  np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc = 1 + 0.045 * Cpm
    Sh = 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def ssim(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x.astype(np.float64), y.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = cv2.GaussianBlur(x, (11, 11), 1.5), cv2.GaussianBlur(y, (11, 11), 1.5)
    sxx = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mx * mx
    syy = cv2.GaussianBlur(y * y, (11, 11), 1.5) - my * my
    sxy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def retouch_metrics(result8: np.ndarray, reference8: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Compare un résultat (uint8 sRGB) à la référence (même taille)."""
    if result8.shape != reference8.shape:
        result8 = cv2.resize(result8, (reference8.shape[1], reference8.shape[0]), interpolation=cv2.INTER_AREA)
    de = delta_e2000(_srgb_to_lab(result8), _srgb_to_lab(reference8))
    yr = cv2.cvtColor(result8, cv2.COLOR_RGB2GRAY).astype(np.float64)
    yf = cv2.cvtColor(reference8, cv2.COLOR_RGB2GRAY).astype(np.float64)
    mse = ((yr - yf) ** 2).mean()
    out = {"delta_e00": float(de.mean()), "delta_e00_p95": float(np.percentile(de, 95)),
           "psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-9))), "ssim": ssim(yr, yf)}
    if mask is not None and mask.any():
        out["delta_e00_sujet"] = float(de[mask].mean())
    return out
