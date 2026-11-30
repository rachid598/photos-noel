"""Filtres de base : redimensionnement, filtre guidé (He et al.), flous."""
from __future__ import annotations

import cv2
import numpy as np


def resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) == (width, height):
        return img
    interp = cv2.INTER_AREA if width < w else cv2.INTER_CUBIC
    out = cv2.resize(img, (int(width), int(height)), interpolation=interp)
    if img.ndim == 3 and out.ndim == 2:
        out = out[..., None]
    return out


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return resize(img, max(1, round(w * s)), max(1, round(h * s)))


def box(x: np.ndarray, r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien. Les grands rayons sont calculés à résolution réduite
    (résultat visuellement identique, 10 à 50 fois plus rapide)."""
    if sigma <= 0.05:
        return x
    h, w = x.shape[:2]
    f = int(sigma / 4)
    if f >= 2 and min(h, w) // f >= 8:
        small = cv2.resize(x, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        sb = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / f, sigmaY=sigma / f, borderType=cv2.BORDER_REFLECT)
        out = cv2.resize(sb, (w, h), interpolation=cv2.INTER_LINEAR)
        if x.ndim == 3 and out.ndim == 2:
            out = out[..., None]
        return out
    return cv2.GaussianBlur(x, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT)


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, r: int, eps: float,
                       subsample: int = 1) -> np.ndarray:
    """Filtre guidé rapide (guide en niveaux de gris). Préserve les contours, sans halo."""
    I, p = guide.astype(np.float32), src.astype(np.float32)
    H, W = I.shape[:2]
    s = max(1, int(subsample))
    if s > 1:
        Is = cv2.resize(I, (max(1, W // s), max(1, H // s)), interpolation=cv2.INTER_AREA)
        ps = cv2.resize(p, (max(1, W // s), max(1, H // s)), interpolation=cv2.INTER_AREA)
        rs = max(1, r // s)
    else:
        Is, ps, rs = I, p, r
    mI, mp = box(Is, rs), box(ps, rs)
    cov = box(Is * ps, rs) - mI * mp
    var = box(Is * Is, rs) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    ma, mb = box(a, rs), box(b, rs)
    if s > 1:
        ma = cv2.resize(ma, (W, H), interpolation=cv2.INTER_LINEAR)
        mb = cv2.resize(mb, (W, H), interpolation=cv2.INTER_LINEAR)
    return ma * I + mb


def guided_filter_color(guide: np.ndarray, src: np.ndarray, r: int, eps: float,
                        subsample: int = 1) -> np.ndarray:
    """Filtre guidé avec guide couleur (meilleur sur les cheveux) - version rapide."""
    H, W = guide.shape[:2]
    s = max(1, int(subsample))
    if s > 1:
        size = (max(1, W // s), max(1, H // s))
        I = cv2.resize(guide, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        p = cv2.resize(src, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        r = max(1, r // s)
    else:
        I, p = guide.astype(np.float32), src.astype(np.float32)
    mI = box(I, r)
    mp = box(p, r)
    mIp = box(I * p[..., None], r)
    cov = mIp - mI * mp[..., None]
    # Matrice de covariance 3x3 par pixel
    vrr = box(I[..., 0] * I[..., 0], r) - mI[..., 0] ** 2 + eps
    vrg = box(I[..., 0] * I[..., 1], r) - mI[..., 0] * mI[..., 1]
    vrb = box(I[..., 0] * I[..., 2], r) - mI[..., 0] * mI[..., 2]
    vgg = box(I[..., 1] * I[..., 1], r) - mI[..., 1] ** 2 + eps
    vgb = box(I[..., 1] * I[..., 2], r) - mI[..., 1] * mI[..., 2]
    vbb = box(I[..., 2] * I[..., 2], r) - mI[..., 2] ** 2 + eps
    # Inverse analytique
    irr = vgg * vbb - vgb * vgb
    irg = vgb * vrb - vrg * vbb
    irb = vrg * vgb - vgg * vrb
    igg = vrr * vbb - vrb * vrb
    igb = vrb * vrg - vrr * vgb
    ibb = vrr * vgg - vrg * vrg
    det = vrr * irr + vrg * irg + vrb * irb
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    c0, c1, c2 = cov[..., 0], cov[..., 1], cov[..., 2]
    a0 = (irr * c0 + irg * c1 + irb * c2) / det
    a1 = (irg * c0 + igg * c1 + igb * c2) / det
    a2 = (irb * c0 + igb * c1 + ibb * c2) / det
    b = mp - a0 * mI[..., 0] - a1 * mI[..., 1] - a2 * mI[..., 2]
    A = np.stack([box(a0, r), box(a1, r), box(a2, r)], axis=-1)
    B = box(b, r)
    if s > 1:
        A = cv2.resize(A, (W, H), interpolation=cv2.INTER_LINEAR)
        B = cv2.resize(B, (W, H), interpolation=cv2.INTER_LINEAR)
    G = guide.astype(np.float32)
    return (A[..., 0] * G[..., 0] + A[..., 1] * G[..., 1] + A[..., 2] * G[..., 2] + B).astype(np.float32)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Estimation rapide de l'écart-type du bruit (méthode d'Immerkær)."""
    g = gray.astype(np.float32)
    if g.shape[0] < 8 or g.shape[1] < 8:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REFLECT)
    # Ignore les zones texturées (contours) : on garde les 50 % les plus calmes
    a = np.abs(conv[1:-1, 1:-1])
    thr = np.percentile(a, 50)
    a = a[a <= thr]
    H, W = g.shape
    return float(np.sqrt(np.pi / 2.0) * a.mean() / 6.0 * 1.6) if a.size else 0.0


def sharpness_metric(gray: np.ndarray) -> float:
    """Netteté : variance du laplacien normalisée (indépendante de l'exposition)."""
    g = gray.astype(np.float32)
    m = float(g.mean()) + 1e-3
    lap = cv2.Laplacian(g / m, cv2.CV_32F, ksize=3)
    return float(lap.var())
