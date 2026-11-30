"""Pipeline photographique adaptatif.

Étapes (en RGB linéaire float32) :
  1. balance des blancs + température/teinte  (gains diagonaux, von Kries)
  2. exposition                               (gain linéaire)
  3. reconstruction des hautes lumières écrêtées
  4. tonalité locale (ombres / hautes lumières)
  5. courbe de tonalité (niveaux, contraste, tons moyens, épaule douce)
  6. couleur en Oklab : vibrance, saturation, protection des tons chair,
     limitation de chroma
  7. réduction du bruit (luminance / chrominance)
— composition éventuelle avec un nouvel arrière-plan —
  8. finition : style (N&B, vintage…), microcontraste, netteté, vignettage
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from ..presets.model import PresetParams
from .analysis import Analysis
from .color import (
    BLOCK_PIXELS,
    LUMA,
    kelvin_to_rgb_gains,
    linear_to_oklab,
    linear_to_srgb,
    oklab_to_linear,
    skin_likelihood,
    smoothstep,
    tint_to_rgb_gains,
)
from .detail import clamp_local, denoise_lab, microcontrast, sharpen, vignette
from .filters import resize_max
from .tone import apply_tone, build_tone_lut, local_tone_gain, reconstruct_clipped


@dataclass
class Adjustments:
    """Réglages manuels propres à une photo (mode avancé), en plus du preset."""
    exposure: float = 0.0  # IL
    temperature: float = 0.0  # -1..1
    tint: float = 0.0
    contrast: float = 0.0
    shadows: float = 0.0
    highlights: float = 0.0
    vibrance: float = 0.0
    saturation: float = 0.0
    sharpen: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Adjustments":
        a = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__:
                try:
                    setattr(a, k, float(v))
                except (TypeError, ValueError):
                    pass
        return a

    def is_neutral(self) -> bool:
        return all(abs(v) < 1e-6 for v in asdict(self).values())


@dataclass
class SessionStats:
    """Statistiques d'une séance pour harmoniser les photos entre elles."""
    exposure_ev: float = 0.0
    wb_log_gains: list[float] = field(default_factory=lambda: [0.0, 0.0])
    spread_ev: float = 0.0
    count: int = 0

    @classmethod
    def from_analyses(cls, analyses: list[Analysis]) -> "SessionStats":
        if not analyses:
            return cls()
        ev = np.array([a.exposure_ev for a in analyses])
        wb = np.array([a.wb_log_gains for a in analyses])
        med = float(np.median(ev))
        return cls(exposure_ev=med, wb_log_gains=[float(x) for x in np.median(wb, axis=0)],
                   spread_ev=float(np.median(np.abs(ev - med))), count=len(analyses))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SessionStats":
        if not d:
            return cls()
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class DevelopParams:
    """Paramètres absolus résolus pour une photo donnée."""
    wb_gains: tuple = (1.0, 1.0, 1.0)
    exposure_ev: float = 0.0
    shadows: float = 0.0
    highlights: float = 0.0
    contrast: float = 0.0
    midtones: float = 0.0
    black: float = 0.0
    white: float = 1.0
    fade: float = 0.0
    vibrance: float = 0.0
    saturation: float = 0.0
    skin_protect: float = 0.85
    max_chroma: float = 0.21
    denoise: float = 0.0
    chroma_denoise: float = 0.0
    noise_sigma: float = 0.0
    sharpen: float = 0.0
    microcontrast: float = 0.0
    vignette: float = 0.0
    look: str = "none"
    look_strength: float = 0.0
    style_ref: dict | None = None


def resolve_params(pp: PresetParams, an: Analysis, intensity: float = 1.0,
                   session: SessionStats | None = None,
                   adj: Adjustments | None = None) -> DevelopParams:
    """Transforme les objectifs d'un preset en paramètres adaptés à la photo."""
    k = float(np.clip(intensity, 0.0, 1.0))
    adj = adj or Adjustments()

    # --- Exposition et balance des blancs (avec harmonisation de séance)
    ev_auto = an.exposure_ev
    wb_auto = np.array(an.wb_log_gains, dtype=np.float64)
    if session is not None and session.count >= 3 and pp.harmonize > 0:
        # Si la séance est hétérogène (lots mélangés), on harmonise moins.
        h = float(pp.harmonize) * float(np.clip(1.2 - session.spread_ev, 0.0, 1.0))
        ev_auto = (1 - h) * ev_auto + h * session.exposure_ev
        wb_auto = (1 - h) * wb_auto + h * np.array(session.wb_log_gains)
    ev = ev_auto * pp.auto_exposure + pp.exposure_bias
    wb = wb_auto * pp.auto_wb
    gains = np.array([np.exp(wb[0] * k), 1.0, np.exp(wb[1] * k)], np.float32)
    gains /= float(gains @ LUMA)
    gains = gains * kelvin_to_rgb_gains(pp.warmth * k + adj.temperature)
    gains = gains * tint_to_rgb_gains(pp.tint * k + adj.tint)
    gains /= float(gains @ LUMA)

    d = DevelopParams()
    d.wb_gains = tuple(float(x) for x in gains)
    d.exposure_ev = float(ev * k + adj.exposure)
    gain = 2.0 ** d.exposure_ev

    # --- Contraste adaptatif : vise un écart-type de log-luminance
    c = pp.contrast
    if pp.target_contrast > 0:
        c += 0.25 * float(np.clip(pp.target_contrast - an.contrast, -1.2, 1.2))
    d.contrast = float(np.clip(c * k + adj.contrast, -0.8, 0.8))

    # --- Ombres / hautes lumières selon le contenu réel
    deep = float(np.clip(an.clip_low * 20 + max(0.0, 0.02 - an.p01 * gain) * 15, 0, 1))
    d.shadows = float(np.clip(pp.shadows * (0.5 + deep) * k + adj.shadows, 0, 1))
    hot = float(np.clip((an.p995 * gain - 0.7) / 0.6 + an.clip_high * 10, 0, 1))
    d.highlights = float(np.clip(pp.highlights * hot * k + adj.highlights, 0, 1))
    d.midtones = float(pp.midtones * k)

    # --- Niveaux automatiques (raisonnables : pas d'étirement brutal)
    lv = pp.auto_levels * k
    p01 = float(linear_to_srgb(np.array([an.p01 * gain]))[0])
    p995 = float(linear_to_srgb(np.array([min(an.p995 * gain, 2.0)]))[0])
    d.black = float(np.clip(p01 * 0.6, 0, 0.06) * lv)
    d.white = float(1.0 - np.clip(1.0 - p995, 0, 0.15) * lv * 0.8)
    d.fade = float(pp.fade * k)

    # --- Couleur : vibrance selon la saturation existante
    vib_scale = float(np.clip(1.0 + (0.06 - an.chroma_median) / 0.04, 0.3, 1.5))
    d.vibrance = float(np.clip(pp.vibrance * vib_scale * k + adj.vibrance, -1, 1))
    d.saturation = float(np.clip(pp.saturation * k + adj.saturation, -1, 1))
    d.skin_protect = float(pp.skin_protect)
    d.max_chroma = float(pp.max_chroma)

    # --- Détails
    d.noise_sigma = float(an.noise_sigma)
    d.denoise = float(pp.denoise * k)
    d.chroma_denoise = float(pp.chroma_denoise * k)
    sharp_scale = float(np.clip(1.25 - an.sharpness * 4.0, 0.6, 1.25))
    d.sharpen = float(np.clip(pp.sharpen * sharp_scale * k + adj.sharpen, 0, 2))
    d.microcontrast = float(pp.microcontrast * k)
    d.vignette = float(pp.vignette * k)
    d.look = pp.look
    d.look_strength = float(pp.look_strength * k)
    d.style_ref = pp.style_ref or None
    return d


def _band_pointwise(rgb: np.ndarray, gains: np.ndarray, tone_gain: np.ndarray | None, lut: np.ndarray,
                    p: DevelopParams) -> np.ndarray:
    """Étapes pixel à pixel 1 à 5 (balance, exposition, hautes lumières,
    tonalité locale déjà calculée, courbe) pour une bande de lignes."""
    out = rgb * gains
    out = reconstruct_clipped(out, rgb)
    if tone_gain is not None:
        out *= tone_gain[..., None]
    return apply_tone(out, lut)


def _color(lab: np.ndarray, skin: np.ndarray, p: DevelopParams) -> np.ndarray:
    """Étape 6 en Oklab (modifie ``lab`` en place) : vibrance, saturation,
    protection des tons chair, plafond doux de chroma."""
    a, b = lab[..., 1], lab[..., 2]
    c = np.hypot(a, b)
    f = np.ones_like(c)
    if abs(p.vibrance) > 1e-4:
        low = np.clip(1.0 - c / 0.16, 0, 1) ** 2
        f = f * (1.0 + p.vibrance * low)
    if abs(p.saturation) > 1e-4:
        f = f * (1.0 + p.saturation)
    # protection des tons chair : la peau ne suit que 30 % des boosts
    f = np.where(f > 1, 1 + (f - 1) * (1 - 0.7 * skin), f)
    c2 = c * f
    # limitation douce de la chroma (évite les couleurs fluo)
    cm = p.max_chroma
    c2 = np.where(c2 > cm * 0.8, cm * 0.8 + cm * 0.2 * np.tanh((c2 - cm * 0.8) / (cm * 0.2)), c2)
    scale = np.where(c > 1e-6, c2 / np.maximum(c, 1e-6), 1.0).astype(np.float32)
    lab[..., 1] = a * scale
    lab[..., 2] = b * scale
    return lab


def develop(rgb: np.ndarray, p: DevelopParams) -> np.ndarray:
    """Corrections photographiques du sujet / de l'image (étapes 1 à 7).

    Économe en mémoire : les cartes à variation lente (tonalité locale, peau)
    sont calculées sur une version réduite, puis les étapes pixel à pixel sont
    fusionnées et appliquées par bandes de lignes dans un seul tableau de sortie.
    """
    h, w = rgb.shape[:2]
    gains = (np.asarray(p.wb_gains, np.float32) * np.float32(2.0 ** p.exposure_ev)).astype(np.float32)
    lut = build_tone_lut(p.contrast, p.midtones, p.black, p.white, p.fade)
    # --- cartes basse résolution
    small = resize_max(rgb, 1024)
    tone_small = local_tone_gain(reconstruct_clipped(small * gains, small), p.shadows, p.highlights)
    skin_src = _band_pointwise(small, gains, tone_small, lut, p)
    skin_small = skin_likelihood(skin_src) * p.skin_protect
    tone_full = None if tone_small is None else cv2.resize(tone_small, (w, h), interpolation=cv2.INTER_LINEAR)
    skin_full = cv2.resize(skin_small, (w, h), interpolation=cv2.INTER_LINEAR)
    del small, skin_src, tone_small, skin_small
    # --- bandes : étapes 1 à 6
    lab = np.empty((h, w, 3), np.float32)
    rows = max(1, BLOCK_PIXELS // max(1, w))
    for r in range(0, h, rows):
        sl = slice(r, r + rows)
        out = _band_pointwise(rgb[sl], gains, None if tone_full is None else tone_full[sl], lut, p)
        lab[sl] = _color(linear_to_oklab(out), skin_full[sl], p)
    del tone_full, skin_full
    # --- étape 7 : réduction du bruit (voisinage) puis retour en linéaire, en place
    lab = denoise_lab(lab, p.denoise, p.chroma_denoise, p.noise_sigma)
    for r in range(0, h, rows):
        sl = slice(r, r + rows)
        lab[sl] = np.maximum(oklab_to_linear(lab[sl]), 0.0)
    return lab


def apply_look(rgb: np.ndarray, look: str, strength: float, style_ref: dict | None = None) -> np.ndarray:
    """Styles globaux, appliqués après la composition (fond compris)."""
    if look == "none" or strength <= 0:
        return rgb
    if look == "reference":
        from .style_ref import apply_style

        return apply_style(rgb, style_ref or {}, strength)
    s = float(np.clip(strength, 0, 1))
    if look == "bw":
        # mélange de canaux type « filtre rouge léger » : peau lumineuse et douce
        mix = np.array([0.36, 0.56, 0.08], np.float32)
        y = rgb @ mix
        bw = np.repeat(y[..., None], 3, axis=2)
        # virage très léger (ton neutre-chaud)
        bw = bw * np.array([1.012, 1.0, 0.982], np.float32)
        return rgb * (1 - s) + bw * s
    lab = linear_to_oklab(rgb)
    L = lab[..., 0]
    if look == "vintage":
        hi = smoothstep(0.45, 0.9, L)
        lo = 1.0 - smoothstep(0.1, 0.5, L)
        lab[..., 1] += s * (0.006 * hi - 0.004 * lo)
        lab[..., 2] += s * (0.018 * hi - 0.012 * lo)
        lab[..., 1:] *= 1.0 - 0.12 * s
    elif look == "warm":
        lab[..., 2] += s * 0.008 * smoothstep(0.2, 0.8, L)
        lab[..., 1] += s * 0.003
    elif look == "festive":
        hi = smoothstep(0.5, 0.95, L)
        lab[..., 2] += s * 0.012 * hi  # reflets dorés
        lab[..., 1] += s * 0.003 * hi
        lab[..., 0] = L + s * 0.02 * hi * (1 - L)  # légère lueur dans les hautes lumières
    elif look == "premium":
        lo = 1.0 - smoothstep(0.05, 0.4, L)
        lab[..., 0] = L - s * 0.02 * lo * L  # noirs plus denses
        lab[..., 2] -= s * 0.004 * lo  # ombres légèrement froides
    elif look == "bright":
        lab[..., 0] = L + s * 0.03 * smoothstep(0.3, 0.9, L) * (1 - L)
        lab[..., 2] -= s * 0.003
    return np.clip(oklab_to_linear(lab), 0, None).astype(np.float32)


def finish(rgb: np.ndarray, p: DevelopParams, subject_alpha: np.ndarray | None = None,
           detail_scale: float = 1.0) -> np.ndarray:
    """Finition : style, microcontraste, netteté (sur le sujet), vignettage.

    ``detail_scale`` < 1 pour les prévisualisations réduites (rayon adapté).
    Travaille en place autant que possible (mémoire).
    """
    out = apply_look(rgb, p.look, p.look_strength, p.style_ref)
    if p.microcontrast > 0 or p.sharpen > 0:
        h, wd = out.shape[:2]
        rows = max(1, BLOCK_PIXELS // max(1, wd))
        lab = out if out is not rgb else np.empty_like(out)
        skin = cv2.resize(skin_likelihood(resize_max(out, 900)), (wd, h), interpolation=cv2.INTER_LINEAR)
        for r in range(0, h, rows):
            lab[r:r + rows] = linear_to_oklab(out[r:r + rows])
        L0 = lab[..., 0].copy()
        wgt = (1 - 0.6 * skin) if subject_alpha is None else np.clip(subject_alpha * 1.2, 0, 1) * (1 - 0.6 * skin)
        L = microcontrast(L0, p.microcontrast, wgt)
        radius = max(0.5, 1.0 * max(h, wd) / 3000.0 * max(detail_scale, 0.4))
        wgt = (1 - 0.35 * skin) if subject_alpha is None else np.clip(subject_alpha * 1.2, 0, 1) * (1 - 0.35 * skin)
        del skin
        L = sharpen(L, p.sharpen * 0.9, radius, p.noise_sigma, wgt)
        del wgt
        # anti-halo global : le résultat reste dans l'enveloppe locale de l'original
        lab[..., 0] = clamp_local(L, L0, radius)
        del L, L0
        for r in range(0, h, rows):
            lab[r:r + rows] = np.maximum(oklab_to_linear(lab[r:r + rows]), 0.0)
        out = lab
    if out is rgb and p.vignette > 0:  # ne jamais modifier l'image d'entrée (cache d'aperçu)
        out = rgb.copy()
    return vignette(out, p.vignette)
