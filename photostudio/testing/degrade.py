"""Dégradations photographiques réalistes et reproductibles (graine fixe).

Chaque fonction prend une image sRGB uint8 et renvoie une image sRGB uint8.
Les traitements se font en lumière linéaire (comme un vrai capteur), puis
l'image est ré-encodée en JPEG de bonne qualité (sauf « jpeg_excessif »).
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from ..core.color import linear_to_srgb, srgb_to_linear

DEGRADATIONS = {
    "sous_exposition": "Sous-exposition (-1,7 IL)",
    "surexposition": "Surexposition (+1,3 IL, hautes lumières écrêtées)",
    "balance_blancs": "Mauvaise balance des blancs (tungstène ou ombre)",
    "bruit": "Bruit numérique (ISO élevé : luminance + chrominance)",
    "flou": "Flou (mise au point ou bougé)",
    "dominante_verte": "Dominante verte (éclairage fluorescent / reflet de fond)",
    "fond_vert_irregulier": "Sujet sur fond vert irrégulièrement éclairé avec ombre",
    "jpeg_excessif": "Compression JPEG excessive (qualité 8 à 14)",
}


def _lin(img8):
    return srgb_to_linear(img8.astype(np.float32) / 255.0)


def _u8(lin):
    return (np.clip(linear_to_srgb(np.clip(lin, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)


def under_exposure(img8, rng):
    return _u8(_lin(img8) * 2 ** -rng.uniform(1.5, 1.9))


def over_exposure(img8, rng):
    return _u8(_lin(img8) * 2 ** rng.uniform(1.1, 1.5))


def white_balance(img8, rng):
    if rng.random() < 0.5:  # tungstène : très orangé
        g = np.array([1.35, 1.0, 0.62], np.float32)
    else:  # ombre / ciel couvert : bleuté
        g = np.array([0.78, 1.0, 1.32], np.float32)
    return _u8(_lin(img8) * g)


def noise(img8, rng):
    lin = _lin(img8) * 0.55  # forte amplification = sous-exposition compensée
    shot = rng.normal(0, 1, lin.shape).astype(np.float32) * np.sqrt(np.clip(lin, 0, 1) * 0.004)
    read = rng.normal(0, 0.006, lin.shape).astype(np.float32)
    h, w = lin.shape[:2]
    chroma = cv2.resize(rng.normal(0, 0.02, (h // 3 + 1, w // 3 + 1, 3)).astype(np.float32), (w, h))
    return _u8((lin + shot + read + chroma * np.sqrt(np.clip(lin, 0.01, 1))) / 0.55)


def blur(img8, rng):
    s = max(img8.shape[:2]) / 1000.0
    if rng.random() < 0.5:
        return cv2.GaussianBlur(img8, (0, 0), 2.2 * s)
    k = max(3, int(9 * s)) | 1  # flou de bougé
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= ker.sum()
    return cv2.filter2D(img8, -1, ker)


def green_cast(img8, rng):
    return _u8(_lin(img8) * np.array([0.82, 1.18, 0.86], np.float32))


def jpeg_excessive(img8, rng):
    buf = io.BytesIO()
    Image.fromarray(img8).save(buf, "JPEG", quality=int(rng.integers(8, 15)))
    return np.asarray(Image.open(buf).convert("RGB"))


def green_screen(img8, rng, alpha: np.ndarray):
    """Recompose le sujet (``alpha``) sur un fond vert inégal avec ombre et reflet vert."""
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0.15, 0.85), rng.uniform(0.0, 0.4)
    light = 1.0 - rng.uniform(0.3, 0.55) * (((xx / w) - cx) ** 2 + ((yy / h) - cy) ** 2)
    green = srgb_to_linear(np.array([rng.uniform(40, 80), rng.uniform(150, 190), rng.uniform(55, 95)],
                                    np.float32) / 255)
    bg = green[None, None] * light[..., None]
    sh = np.zeros_like(alpha)
    dx, dy = int(w * rng.uniform(0.02, 0.06)), int(h * 0.02)
    sh[dy:, dx:] = alpha[:h - dy, :w - dx]
    bg = bg * (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), max(h, w) * 0.02))[..., None]
    fg = _lin(img8)
    edge = np.clip((1 - alpha) * alpha * 4, 0, 1)[..., None]
    fg = fg * (1 - 0.3 * edge) + green[None, None] * 0.3 * edge
    a = alpha[..., None]
    return _u8(fg * a + bg * (1 - a))


FUNCS = {
    "sous_exposition": under_exposure,
    "surexposition": over_exposure,
    "balance_blancs": white_balance,
    "bruit": noise,
    "flou": blur,
    "dominante_verte": green_cast,
    "jpeg_excessif": jpeg_excessive,
}


def degrade(img8: np.ndarray, kind: str, seed: int, alpha: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "fond_vert_irregulier":
        if alpha is None:
            raise ValueError("Un alpha est nécessaire pour la variante fond vert.")
        return green_screen(img8, rng, alpha)
    return FUNCS[kind](img8, rng)
