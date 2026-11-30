"""Composition du sujet détouré sur un nouvel arrière-plan (en lumière linéaire)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..core.color import linear_to_oklab, oklab_to_linear, skin_likelihood
from ..core.filters import gaussian, resize


@dataclass
class BackgroundSettings:
    background_id: str = "studio-gris"
    blur: float = 0.0  # 0..1
    zoom: float = 1.0  # 1..3
    offset_x: float = 0.0  # -1..1
    offset_y: float = 0.0
    brightness: float = 0.0  # -1..1 (en IL x 1.5)
    shadow: float = 0.0  # 0..1 ombre douce
    harmonize: float = 0.35  # 0..1 harmonisation sujet/fond
    light_wrap: float = 0.25  # 0..1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "BackgroundSettings":
        s = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__:
                setattr(s, k, type(getattr(s, k))(v))
        return s


def prepare_background(bg: np.ndarray, settings: BackgroundSettings) -> np.ndarray:
    out = bg
    if settings.blur > 0:
        out = gaussian(out, settings.blur * max(out.shape[:2]) * 0.012)
    if abs(settings.brightness) > 1e-3:
        out = out * np.float32(2.0 ** (settings.brightness * 1.5))
    return out


def harmonize_subject(subject: np.ndarray, alpha: np.ndarray, bg: np.ndarray, amount: float) -> np.ndarray:
    """Rapproche légèrement la tonalité de couleur du sujet de celle du fond.

    Effet volontairement faible et réduit sur la peau (pas de modification de
    la carnation).
    """
    if amount <= 0:
        return subject
    small_s = resize(subject, 128, 128)
    small_a = resize(alpha, 128, 128)
    small_b = resize(bg, 128, 128)
    ls = linear_to_oklab(small_s)
    lb = linear_to_oklab(small_b)
    w = small_a > 0.8
    if w.sum() < 20:
        return subject
    s_ab = ls[w][:, 1:].mean(axis=0)
    b_ab = lb[..., 1:].reshape(-1, 2).mean(axis=0)
    shift = (b_ab - s_ab) * 0.12 * amount
    shift = np.clip(shift, -0.012, 0.012)
    lab = linear_to_oklab(subject)
    skin = skin_likelihood(subject, lab)
    k = (1.0 - 0.75 * skin)[..., None]
    lab[..., 1:] += shift[None, None, :] * k
    return np.clip(oklab_to_linear(lab), 0, None).astype(np.float32)


def soft_shadow(bg: np.ndarray, alpha: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return bg
    H, W = alpha.shape
    S = max(H, W)
    dx, dy = int(S * 0.012), int(S * 0.018)
    sh = np.zeros_like(alpha)
    sh[dy:, dx:] = alpha[: H - dy, : W - dx]
    sh = gaussian(sh, S * 0.02)
    return bg * (1.0 - 0.45 * strength * sh)[..., None]


def light_wrap(subject: np.ndarray, alpha: np.ndarray, bg: np.ndarray, amount: float) -> np.ndarray:
    """La lumière du fond « enveloppe » légèrement les bords du sujet (intégration naturelle)."""
    if amount <= 0:
        return subject
    H, W = alpha.shape
    r = max(1.5, max(H, W) * 0.006)
    inv = 1.0 - alpha
    blur_inv = gaussian(inv, r)
    wrap_col = gaussian(bg * inv[..., None], r) / np.maximum(blur_inv, 1e-4)[..., None]
    m = np.clip(blur_inv * alpha * 2.0, 0, 1) * amount * 0.6
    return subject * (1 - m[..., None]) + wrap_col * m[..., None]


def composite(subject: np.ndarray, alpha: np.ndarray, bg: np.ndarray, settings: BackgroundSettings) -> np.ndarray:
    bg = prepare_background(bg, settings)
    bg = soft_shadow(bg, alpha, settings.shadow)
    subj = harmonize_subject(subject, alpha, bg, settings.harmonize)
    subj = light_wrap(subj, alpha, bg, settings.light_wrap)
    a = alpha[..., None]
    return (subj * a + bg * (1 - a)).astype(np.float32)
