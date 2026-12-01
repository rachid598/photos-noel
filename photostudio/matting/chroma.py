"""Incrustation (chroma key) adaptative pour fonds verts ou bleus.

Principe :
- mesure de « dominance » de la couleur du fond, normalisée par l'intensité
  (k = (G - max(R,B)) / G pour le vert) : insensible aux ombres portées et
  aux variations d'éclairage du fond ;
- estimation d'une *plaque de fond* lisse (k du fond en chaque point,
  interpolé sous le sujet) : le seuil s'adapte localement au fond inégal ;
- alpha progressif (cheveux et contours fins conservés) ;
- protection des vêtements de couleur proche : une zone « couleur de fond »
  enclavée dans le sujet n'est retirée que si elle ressemble vraiment au fond ;
- suppression des reflets (despill) adaptative.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.color import linear_to_srgb, max3
from ..core.filters import gaussian, resize

WORK_SIZE = 640


@dataclass
class ScreenInfo:
    kind: str | None  # "green", "blue" ou None
    confidence: float
    key_rgb: tuple[float, float, float] | None = None  # couleur moyenne du fond (sRGB 0..1)


def _key_channels(rgb: np.ndarray, kind: str):
    if kind == "blue":
        return rgb[..., 2], np.maximum(rgb[..., 0], rgb[..., 1])
    return rgb[..., 1], np.maximum(rgb[..., 0], rgb[..., 2])


def key_measure(rgb_lin: np.ndarray, kind: str, floor: float = 0.02) -> np.ndarray:
    """Dominance normalisée de la couleur du fond (≈ 0 pour le sujet, ≈ 0.5-0.9 pour le fond)."""
    k, other = _key_channels(rgb_lin, kind)
    return ((k - other) / np.maximum(k, floor)).astype(np.float32)


def detect_screen(rgb_lin: np.ndarray) -> ScreenInfo:
    """Détecte un fond vert/bleu en examinant les bords haut, gauche et droit."""
    small = resize(rgb_lin, *_small_size(rgb_lin.shape, 256))
    h, w = small.shape[:2]
    m = np.zeros((h, w), bool)
    m[: int(h * 0.12), :] = True
    m[:, : int(w * 0.08)] = True
    m[:, w - int(w * 0.08):] = True
    m[int(h * 0.85):, :] = False  # le bas contient souvent le sujet ou le sol
    s = linear_to_srgb(small)
    best = ScreenInfo(None, 0.0)
    for kind in ("green", "blue"):
        k = key_measure(small, kind)
        frac = float((k[m] > 0.28).mean())
        if frac > best.confidence:
            sel = m & (k > 0.28)
            key = tuple(float(x) for x in s[sel].mean(axis=0)) if sel.any() else None
            # Un vrai fond d'incrustation est saturé ET uniforme (même mal éclairé,
            # la mesure normalisée varie peu). Un ciel, un dégradé bleu ou un
            # drapeau varient beaucoup plus : ce n'est pas un fond à incruster.
            # (banque de test : vrais fonds CV ≤ 0,06 ; fonds photo bleus CV ≥ 0,19)
            ks = k[sel]
            uniform = ks.size > 0 and float(np.median(ks)) >= 0.5 and float(ks.std() / max(ks.mean(), 1e-3)) < 0.12
            best = ScreenInfo(kind if (frac >= 0.5 and uniform) else None, frac, key)
    if best.kind is None:
        best = ScreenInfo(None, best.confidence, best.key_rgb)
    return best


def screen_from_color(rgb_srgb: tuple[float, float, float]) -> str:
    """Pipette : déduit le type de fond (vert/bleu) d'une couleur choisie."""
    r, g, b = rgb_srgb
    return "blue" if b > g else "green"


def _small_size(shape, max_side):
    h, w = shape[:2]
    s = min(1.0, max_side / max(h, w))
    return max(1, round(w * s)), max(1, round(h * s))


def _fill_plate(values: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Interpolation lisse (convolution normalisée multi-échelle) des valeurs du fond."""
    v = values * mask
    out = np.zeros_like(values)
    filled = np.zeros_like(values)
    for s in (sigma, sigma * 2.5, sigma * 6):
        num = gaussian(v, s)
        den = gaussian(mask.astype(np.float32), s)
        est = num / np.maximum(den, 1e-6)
        conf = np.clip(den * 4, 0, 1)
        out = out + (1 - filled) * conf * est
        filled = filled + (1 - filled) * conf
    rest = 1 - filled
    if (rest > 1e-3).any():
        out = out + rest * (float(values[mask > 0.5].mean()) if (mask > 0.5).any() else 0.6)
    return out


def chroma_alpha(rgb_lin: np.ndarray, kind: str, tolerance: float = 0.5,
                 protect_subject: bool = True) -> np.ndarray:
    """Calcule l'alpha (1 = sujet) d'une photo sur fond vert ou bleu.

    ``tolerance`` 0..1 : plus élevé = retire davantage de fond (bords plus fins).
    """
    H, W = rgb_lin.shape[:2]
    k_full = key_measure(rgb_lin, kind)
    ws = _small_size(rgb_lin.shape, WORK_SIZE)
    k_small = resize(k_full, *ws)
    lum_small = resize(max3(rgb_lin), *ws)
    # 1) plaque de fond : k du fond, interpolé sous le sujet
    border = np.concatenate([k_small[:4].ravel(), k_small[:, :4].ravel(), k_small[:, -4:].ravel()])
    ref = float(np.percentile(border, 60)) if border.size else 0.6
    ref = max(ref, 0.2)
    bg_conf = (k_small > ref * 0.7).astype(np.float32)
    bg_conf = cv2.erode(bg_conf, np.ones((3, 3), np.uint8))
    plate = _fill_plate(k_small, bg_conf, sigma=max(ws) * 0.03)
    plate = np.maximum(plate, ref * 0.5)
    plate_full = resize(plate, W, H)
    # 2) alpha progressif (calculs en place : mémoire bornée)
    t = float(np.clip(tolerance, 0, 1))
    lo, hi = 0.12 + 0.08 * (1 - t), 0.62 + 0.18 * (1 - t)
    alpha = k_full / plate_full
    del k_full, plate_full
    alpha -= np.float32(lo)
    alpha /= np.float32(hi - lo)
    np.clip(alpha, 0, 1, out=alpha)
    np.subtract(np.float32(1.0), alpha, out=alpha)
    # 2b) détails fins (mèches de cheveux sombres) : la mesure normalisée les
    #     confond avec une ombre du fond. Une mesure différentielle (linéaire
    #     vis-à-vis du mélange) est utilisée là où l'image est texturée près du
    #     sujet ; les ombres portées, lisses, ne sont pas concernées.
    kc, other = _key_channels(rgb_lin, kind)
    d_full = kc - other
    del other
    np.maximum(d_full, 0, out=d_full)
    d_small = resize(d_full, *ws)
    dplate = _fill_plate(d_small, bg_conf, sigma=max(ws) * 0.03)
    dref = float(np.percentile(d_small[bg_conf > 0.5], 60)) if (bg_conf > 0.5).any() else 0.2
    dplate_full = resize(np.maximum(dplate, dref * 0.3), W, H)
    a_diff = d_full / dplate_full  # quasi linéaire vis-à-vis du mélange
    a_diff -= np.float32(0.03)
    a_diff /= np.float32(0.9)
    np.clip(a_diff, 0, 1, out=a_diff)
    np.subtract(np.float32(1.0), a_diff, out=a_diff)
    S = max(H, W)
    hp = gaussian(d_full, S * 0.004)
    np.subtract(d_full, hp, out=hp)
    np.abs(hp, out=hp)
    hp /= dplate_full
    del d_full, dplate_full
    tex = gaussian(hp, S * 0.004)
    del hp
    tex -= np.float32(0.03)
    tex /= np.float32(0.06)
    np.clip(tex, 0, 1, out=tex)
    a_s = resize(alpha, *ws)
    kn = max(3, int(max(ws) * 0.04)) | 1
    near = cv2.dilate((a_s > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn)))
    tex *= resize(gaussian(near.astype(np.float32), kn / 6), W, H)  # tex devient le poids des détails
    np.maximum(alpha, a_diff, out=a_diff)
    a_diff -= alpha
    a_diff *= tex
    alpha += a_diff
    del a_diff, tex
    # pixels très sombres : la mesure est peu fiable -> sujet
    mx = max3(rgb_lin)
    dark = mx < 0.004
    alpha[dark] = np.maximum(alpha[dark], 0.8)
    # 3) protection des vêtements de couleur proche du fond
    if protect_subject:
        # a) luminance très différente de celle du fond à cet endroit (tissu vert
        #    foncé) : on garde. Les ombres portées (~0.5-0.8) restent du fond.
        border_l = np.concatenate([lum_small[:4].ravel(), lum_small[:, :4].ravel(), lum_small[:, -4:].ravel()])
        lref = float(np.median(border_l)) if border_l.size else 0.3
        lmask = bg_conf * ((lum_small > lref * 0.3) & (lum_small < lref * 2.5))
        if lmask.sum() > 50:
            lplate = _fill_plate(lum_small, lmask.astype(np.float32), sigma=max(ws) * 0.03)
            lratio = resize(lum_small / np.maximum(lplate, 1e-4), W, H)
            prot = np.clip((0.26 - lratio) / 0.08, 0, 1)
            prot = gaussian(prot, max(H, W) * 0.002)
            alpha = np.maximum(alpha, prot * ~dark)
        # b) zones enclavées dans le sujet qui ne ressemblent pas au fond
        alpha = _protect_enclosed(alpha, rgb_lin, k_small, plate, lum_small, ws, kind)
    # 4) nettoyage : petites taches isolées dans le fond, petits trous dans le sujet
    del mx, dark
    alpha = _cleanup(alpha)
    return alpha.astype(np.float32, copy=False)


def _protect_enclosed(alpha, rgb_lin, k_small, plate, lum_small, ws, kind):
    H, W = alpha.shape
    a_small = resize(alpha, *ws)
    bgmask = (a_small < 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bgmask, connectivity=4)
    if n <= 1:
        return alpha
    h, w = bgmask.shape
    # luminance typique du fond à proximité (pour distinguer un tissu vert d'un trou)
    bg_lum = float(np.median(lum_small[bgmask > 0])) if bgmask.any() else 0.3
    keep_fg = np.zeros((h, w), np.float32)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        touches_main = y == 0 or x == 0 or x + cw >= w
        if touches_main and area > 0.01 * h * w:
            continue  # fond principal
        sel = labels == i
        kr = float(np.median(k_small[sel] / np.maximum(plate[sel], 1e-3)))
        lum = float(np.median(lum_small[sel]))
        looks_like_screen = kr > 0.8 and 0.55 < lum / max(bg_lum, 1e-4) < 1.6
        if not looks_like_screen:
            keep_fg[sel] = 1.0
    if keep_fg.any():
        keep_fg = cv2.dilate(keep_fg, np.ones((3, 3), np.uint8))
        kf = resize(keep_fg, W, H)
        alpha = np.maximum(alpha, np.clip(kf, 0, 1))
    return alpha


def _cleanup(alpha: np.ndarray) -> np.ndarray:
    H, W = alpha.shape
    ws = _small_size(alpha.shape, WORK_SIZE)
    a = resize(alpha, *ws)
    fg = (a > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        biggest = areas.max()
        small = np.zeros_like(a)
        for i, ar in enumerate(areas, start=1):
            if ar < max(30, biggest * 0.002):
                small[labels == i] = 1
        if small.any():
            sm = resize(cv2.dilate(small, np.ones((3, 3), np.uint8)), W, H)
            alpha = alpha * (1 - np.clip(sm, 0, 1))
    # bouche les petits trous à l'intérieur du sujet
    bg = (a < 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    holes = np.zeros_like(a)
    h, w = a.shape
    for i in range(1, n):
        x, y, cw, ch, ar = stats[i]
        if x > 0 and y > 0 and x + cw < w and y + ch < h and ar < h * w * 0.0008:
            holes[labels == i] = 1
    if holes.any():
        alpha = np.maximum(alpha, np.clip(resize(cv2.dilate(holes, np.ones((3, 3), np.uint8)), W, H), 0, 1))
    return alpha


def despill(rgb_lin: np.ndarray, alpha: np.ndarray, kind: str, strength: float = 1.0) -> np.ndarray:
    """Supprime les reflets verts/bleus du sujet en préservant les vrais vêtements verts.

    - plein effet sur la bordure (cheveux, contours) ;
    - effet réduit à l'intérieur du sujet, nul sur les couleurs franchement
      vertes (un pull vert reste vert).
    Traitement par bandes de lignes (mémoire bornée).
    """
    if strength <= 0:
        return rgb_lin
    ch = 2 if kind == "blue" else 1
    o1, o2 = [c for c in (0, 1, 2) if c != ch]
    edge = np.clip((1.0 - alpha) * 4, 0, 1)
    np.maximum(edge, np.clip(1 - gaussian(alpha, max(alpha.shape) * 0.004), 0, 1) * 2, out=edge)
    out = np.empty_like(rgb_lin)
    H, W = alpha.shape
    rows = max(1, (1 << 20) // max(1, W))
    lum_k = (0.7152 if ch == 1 else 0.0722) * 0.6
    for r in range(0, H, rows):
        sl = slice(r, r + rows)
        x = rgb_lin[sl]
        k = x[..., ch]
        limit = np.maximum(x[..., o1], x[..., o2]) * 0.55 + (x[..., o1] + x[..., o2]) * 0.225
        spill = np.maximum(k - limit, 0)
        inner_w = np.clip((0.4 - spill / np.maximum(k, 1e-4)) / 0.25, 0, 1)  # forte dominante = vrai objet coloré
        removed = spill * (np.clip(np.maximum(edge[sl], inner_w * 0.85), 0, 1) * strength)
        o = x.copy()
        o[..., ch] = k - removed
        # compensation partielle de luminance (évite des contours assombris)
        o += (removed * lum_k)[..., None]
        out[sl] = o
    return out
