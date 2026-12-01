"""Composition du sujet détouré sur un nouvel arrière-plan (en lumière linéaire)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..core.color import linear_to_oklab, oklab_to_linear, skin_map
from ..core.filters import gaussian, resize


@dataclass
class BackgroundSettings:
    background_id: str = "original"  # par défaut : décor réel conservé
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

    Effet volontairement faible, appliqué comme un gain RGB global, et réduit
    sur la peau (pas de modification de la carnation).
    """
    if amount <= 0:
        return subject
    small_s = resize(subject, 128, 128)
    small_a = resize(alpha, 128, 128)
    small_b = resize(bg, 128, 128)
    w = small_a > 0.8
    if w.sum() < 20:
        return subject
    ls = linear_to_oklab(small_s)
    lb = linear_to_oklab(small_b)
    mean_s = ls[w].mean(axis=0)
    b_ab = lb[..., 1:].reshape(-1, 2).mean(axis=0)
    shift = np.clip((b_ab - mean_s[1:]) * 0.12 * amount, -0.012, 0.012)
    target = mean_s.copy()
    target[1:] += shift
    rgb0 = oklab_to_linear(mean_s[None, None, :])[0, 0]
    rgb1 = oklab_to_linear(target[None, None, :])[0, 0]
    gain = (np.maximum(rgb1, 1e-4) / np.maximum(rgb0, 1e-4)).astype(np.float32)
    k = 1.0 - 0.75 * skin_map(subject, max_side=512)
    out = subject.copy()
    for c in range(3):
        out[..., c] *= 1 + (float(gain[c]) - 1) * k
    return out


def soft_shadow(bg: np.ndarray, alpha: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return bg
    H, W = alpha.shape
    S = max(H, W)
    dx, dy = int(S * 0.012), int(S * 0.018)
    sh = np.zeros_like(alpha)
    sh[dy:, dx:] = alpha[: H - dy, : W - dx]
    g = 1.0 - 0.45 * strength * gaussian(sh, S * 0.02)
    out = bg if bg.flags.writeable else bg.copy()
    for c in range(3):
        out[..., c] *= g
    return out


def light_wrap(subject: np.ndarray, alpha: np.ndarray, bg: np.ndarray, amount: float) -> np.ndarray:
    """La lumière du fond « enveloppe » légèrement les bords du sujet (intégration
    naturelle). Calcul canal par canal, en place (mémoire)."""
    if amount <= 0:
        return subject
    H, W = alpha.shape
    r = max(1.5, max(H, W) * 0.006)
    inv = 1.0 - alpha
    blur_inv = gaussian(inv, r)
    m = np.clip(blur_inv * alpha * 2.0, 0, 1) * (amount * 0.6)
    np.maximum(blur_inv, 1e-4, out=blur_inv)
    out = subject if subject.flags.writeable else subject.copy()
    for c in range(3):
        wc = gaussian(bg[..., c] * inv, r) / blur_inv
        out[..., c] = out[..., c] * (1 - m) + wc * m
    return out


def composite(subject: np.ndarray, alpha: np.ndarray, bg: np.ndarray, settings: BackgroundSettings) -> np.ndarray:
    """Le résultat est écrit dans une copie du sujet (le sujet d'origine est conservé)."""
    bg = prepare_background(bg, settings)
    bg = soft_shadow(bg, alpha, settings.shadow)
    subj = harmonize_subject(subject, alpha, bg, settings.harmonize)
    if subj is subject:
        subj = subject.copy()
    subj = light_wrap(subj, alpha, bg, settings.light_wrap)
    inv = 1.0 - alpha
    for c in range(3):
        subj[..., c] = subj[..., c] * alpha + bg[..., c] * inv
    return subj
