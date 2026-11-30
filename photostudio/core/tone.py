"""Courbes de tonalité et tonalité locale (ombres / hautes lumières)."""
from __future__ import annotations

import numpy as np

from .color import linear_to_srgb, max3, srgb_to_linear
from .filters import guided_filter_gray, resize


def monotone_curve(xs: list[float], ys: list[float], n: int = 4096) -> np.ndarray:
    """LUT d'une spline cubique monotone (Fritsch-Carlson) : jamais d'inversion de tons."""
    x = np.asarray(xs, np.float64)
    y = np.asarray(ys, np.float64)
    d = np.diff(y) / np.diff(x)
    m = np.zeros_like(y)
    m[1:-1] = (d[:-1] + d[1:]) / 2
    m[0], m[-1] = d[0], d[-1]
    for i in range(len(d)):
        if d[i] == 0:
            m[i] = m[i + 1] = 0
        else:
            a, b = m[i] / d[i], m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9:
                t = 3 / np.sqrt(s)
                m[i], m[i + 1] = t * a * d[i], t * b * d[i]
    t = np.linspace(0, 1, n)
    idx = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
    h = x[idx + 1] - x[idx]
    s = (t - x[idx]) / h
    h00 = (1 + 2 * s) * (1 - s) ** 2
    h10 = s * (1 - s) ** 2
    h01 = s * s * (3 - 2 * s)
    h11 = s * s * (s - 1)
    out = h00 * y[idx] + h10 * h * m[idx] + h01 * y[idx + 1] + h11 * h * m[idx + 1]
    return np.clip(out, 0, 1).astype(np.float32)


def apply_lut(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    n = len(lut) - 1
    xi = np.clip(x, 0.0, 1.0) * n
    i0 = np.floor(xi).astype(np.int32)
    i1 = np.minimum(i0 + 1, n)
    f = xi - i0
    return lut[i0] * (1 - f) + lut[i1] * f


def build_tone_lut(contrast: float, midtones: float, black: float, white: float,
                   fade: float = 0.0, n: int = 4096) -> np.ndarray:
    """LUT (domaine perceptif sRGB) : niveaux, contraste en S, tons moyens, fondu.

    contrast  : -1..1 (0 = neutre)
    midtones  : -1..1 (positif = éclaircit les tons moyens)
    black/white : points noir/blanc en entrée perceptive (0..0.2 / 0.8..1)
    fade      : 0..1 relève les noirs (look « film » / vintage)
    """
    c = float(np.clip(contrast, -1, 1))
    p = 0.46  # ≈ gris moyen 18 %
    xs = [0.0, 0.12, 0.25, p, 0.72, 0.88, 1.0]
    ys = [0.0, 0.12 - 0.030 * c, 0.25 - 0.045 * c, p, 0.72 + 0.040 * c, 0.88 + 0.020 * c, 1.0]
    lut = monotone_curve(xs, ys, n)
    t = np.linspace(0, 1, n, dtype=np.float32)
    # niveaux
    b, w = float(black), float(max(white, black + 0.3))
    lv = np.clip((t - b) / (w - b), 0, 1)
    lut = apply_lut(lv, lut)
    # tons moyens (gamma perceptif)
    g = 2.0 ** (-0.45 * float(np.clip(midtones, -1, 1)))
    lut = lut ** g
    if fade > 0:
        lut = fade * 0.08 + lut * (1 - fade * 0.08 - fade * 0.03)
    return lut.astype(np.float32)


def highlight_shoulder(x: np.ndarray, knee: float = 0.78) -> np.ndarray:
    """Compression douce au-dessus du genou : récupère les hautes lumières > 1."""
    y = x.copy()
    m = x > knee
    if m.any():
        r = 1.0 - knee
        y[m] = knee + r * np.tanh((x[m] - knee) / r)
    return y


def apply_tone(rgb: np.ndarray, lut: np.ndarray, knee: float = 0.78) -> np.ndarray:
    """Applique la courbe sur la norme max(RGB) : teinte conservée, pas d'écrêtage coloré."""
    norm = max3(rgb)
    norm = np.maximum(norm, 1e-6)
    n2 = highlight_shoulder(norm, knee)
    p = linear_to_srgb(n2)
    p2 = apply_lut(p, lut)
    n3 = srgb_to_linear(p2)
    ratio = n3 / norm
    out = rgb * ratio[..., None]
    return out


def reconstruct_clipped(rgb: np.ndarray, src: np.ndarray, thr: float = 0.95) -> np.ndarray:
    """Hautes lumières écrêtées dans l'original.

    Lorsque deux canaux ou plus sont écrêtés, la couleur d'origine n'est plus
    fiable : on la neutralise progressivement (évite les taches jaunes ou
    magenta). Un seul canal écrêté (peau très claire) : la teinte est conservée.
    """
    mid = np.maximum(np.minimum(src[..., 0], src[..., 1]),
                     np.minimum(np.maximum(src[..., 0], src[..., 1]), src[..., 2]))
    w = np.clip((mid - thr) / (1.0 - thr), 0, 1)
    if not (w > 0).any():
        return rgb
    lum = max3(rgb)[..., None]
    w = (w * 0.7)[..., None]
    return rgb * (1 - w) + lum * w


def local_tone_gain(rgb: np.ndarray, shadows: float, highlights: float,
                    radius_frac: float = 0.03) -> np.ndarray | None:
    """Carte de gain (2D) éclaircissant les ombres / assombrissant les hautes
    lumières localement. Couche de base = filtre guidé sur log2(L) (préserve
    les contours : pas de halo marqué). Amplitudes modérées : pas d'effet HDR.
    ``rgb`` peut être une version réduite de l'image : la carte est lisse.
    """
    if abs(shadows) < 1e-3 and abs(highlights) < 1e-3:
        return None
    lum = np.maximum(max3(rgb) * 0.5 + (rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)) * 0.5, 1e-5)
    logl = np.log2(lum).astype(np.float32)
    r = max(2, int(radius_frac * max(logl.shape)))
    base = guided_filter_gray(logl, logl, r, eps=0.35, subsample=2)
    # base en IL ; gris moyen ≈ -2.5 IL
    sh_w = np.clip((-3.0 - base) / 4.0 + 0.5, 0, 1) ** 1.5  # poids zones sombres
    hl_w = np.clip((base + 1.6) / 1.6, 0, 1) ** 1.5  # poids zones claires
    delta = 1.2 * shadows * sh_w - 1.0 * highlights * hl_w
    return np.exp2(delta).astype(np.float32)


def local_tone(rgb: np.ndarray, shadows: float, highlights: float, radius_frac: float = 0.03) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = resize(rgb, max(1, w // max(1, int(max(h, w) / 1024))), max(1, h // max(1, int(max(h, w) / 1024))))
    g = local_tone_gain(small, shadows, highlights, radius_frac)
    if g is None:
        return rgb
    return rgb * resize(g, w, h)[..., None]
