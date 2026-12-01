"""Moteur de détourage : choix de la méthode, combinaison hybride, retouches manuelles."""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from ..core.color import linear_to_srgb
from ..core.filters import gaussian, guided_filter_color
from . import ai, chroma

log = logging.getLogger(__name__)

MATTING_MODES = {
    "auto": "Automatique",
    "chroma": "Fond vert / bleu",
    "ai": "Détourage intelligent (IA)",
    "hybrid": "Hybride (fond vert + IA)",
    "none": "Aucun (garder le fond d'origine)",
}


@dataclass
class MattingSettings:
    mode: str = "auto"
    screen: str = "auto"  # "auto", "green", "blue"
    tolerance: float = 0.5  # 0..1
    despill: float = 1.0  # 0..1
    edge_shift: float = 0.0  # -1..1 (négatif = contracte)
    feather: float = 0.0  # 0..1 adoucissement des bords
    protect_clothes: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MattingSettings":
        m = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__:
                setattr(m, k, type(getattr(m, k))(v))
        return m


@dataclass
class Stroke:
    """Coup de pinceau manuel (coordonnées normalisées 0..1)."""
    mode: str  # "keep" (conserver) ou "erase" (effacer)
    points: list = field(default_factory=list)
    radius: float = 0.02  # relatif au plus grand côté
    hardness: float = 0.6

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Stroke":
        return cls(mode=d.get("mode", "keep"), points=[list(map(float, p)) for p in d.get("points", [])],
                   radius=float(d.get("radius", 0.02)), hardness=float(d.get("hardness", 0.6)))


@dataclass
class MattingResult:
    alpha: np.ndarray | None  # float32 H×W, None = pas de détourage
    method: str  # méthode réellement utilisée
    screen: str | None = None
    screen_confidence: float = 0.0


def resolve_method(settings: MattingSettings, screen: chroma.ScreenInfo, ai_ok: bool) -> str:
    mode = settings.mode
    if mode == "none":
        return "none"
    if mode == "chroma":
        return "chroma"
    if mode == "ai":
        return "ai" if ai_ok else ("chroma" if screen.kind else "none")
    if mode == "hybrid":
        if ai_ok:
            return "hybrid"
        return "chroma"
    # automatique
    if screen.kind:
        return "hybrid" if ai_ok else "chroma"
    return "ai" if ai_ok else "none"


def refine_ai(rgb_lin: np.ndarray, matte_low: np.ndarray) -> np.ndarray:
    """Remet la matte IA à pleine résolution en suivant les contours de l'image."""
    H, W = rgb_lin.shape[:2]
    up = cv2.resize(matte_low, (W, H), interpolation=cv2.INTER_LINEAR)
    guide = linear_to_srgb(rgb_lin)
    r = max(2, int(max(H, W) * 0.006))
    sub = max(1, int(max(H, W) / 1200))
    ref = guided_filter_color(guide, up, r, eps=2e-4, subsample=sub)
    ref = np.clip(ref, 0, 1)
    # Ne change pas les zones franches (évite les fuites dans le fond)
    certain = (up > 0.97) | (up < 0.03)
    certain = cv2.erode(certain.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ref[certain] = up[certain]
    # Contours francs (épaules, vêtements) : la transition héritée de la basse
    # résolution est resserrée, sauf là où l'image est texturée (cheveux, poils)
    # pour conserver la finesse des mèches.
    if os.environ.get("PHOTOSTUDIO_NO_TIGHT") == "1":  # comparaison (banc d'essai)
        return ref.astype(np.float32)
    lum = guide @ np.array([0.299, 0.587, 0.114], np.float32)
    k = max(1, int(max(H, W) * 0.002))
    mean = cv2.blur(lum, (2 * k + 1, 2 * k + 1))
    var = cv2.blur(lum * lum, (2 * k + 1, 2 * k + 1)) - mean * mean
    hp = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 1.0))
    texture = cv2.blur(hp, (2 * k + 1, 2 * k + 1)) / (np.sqrt(np.maximum(var, 0)) + 0.02)
    w_sharp = np.clip(1.0 - (texture - 0.15) / 0.25, 0, 1)
    tight = np.clip((ref - 0.2) / 0.6, 0, 1)
    tight = tight * tight * (3 - 2 * tight)
    ref = ref * (1 - w_sharp) + tight * w_sharp
    return ref.astype(np.float32)


def combine_hybrid(alpha_chroma: np.ndarray, alpha_ai: np.ndarray) -> np.ndarray:
    """Hybride : précision du chroma key sur les cheveux + robustesse de l'IA.

    - au cœur du sujet selon l'IA : on garde le sujet même si sa couleur
      ressemble au fond (vêtement vert) ;
    - loin du sujet selon l'IA : on retire les zones pleines (pied de lumière,
      objet, autre personne en arrière-plan), jamais les mèches fines ;
    - dans la bande de transition : alpha du chroma key (détail des cheveux).
    Les régions (cœur, voisinage) sont grossières : calculées à résolution réduite.
    """
    H, W = alpha_ai.shape
    s = min(1.0, 1024 / max(H, W))
    sw, sh = max(1, round(W * s)), max(1, round(H * s))
    ai_s = cv2.resize(alpha_ai, (sw, sh), interpolation=cv2.INTER_AREA)
    ch_s = cv2.resize(alpha_chroma, (sw, sh), interpolation=cv2.INTER_AREA)
    S = max(sw, sh)
    k = max(3, int(S * 0.012)) | 1
    core = cv2.erode((ai_s > 0.9).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    k2 = max(5, int(S * 0.035)) | 1
    near = cv2.dilate((ai_s > 0.1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    core_f = gaussian(core.astype(np.float32), k / 3)
    far_f = 1.0 - gaussian(near.astype(np.float32), k2 / 4)
    k3 = max(3, int(S * 0.01)) | 1
    solid = cv2.morphologyEx((ch_s > 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k3, k3)))
    solid = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k3, k3)))
    far_f = far_f * gaussian(solid.astype(np.float32), k3 / 3)
    core_f = cv2.resize(core_f, (W, H), interpolation=cv2.INTER_LINEAR)
    far_f = cv2.resize(far_f, (W, H), interpolation=cv2.INTER_LINEAR)
    a = np.maximum(alpha_chroma, alpha_ai * core_f)
    a = a * (1 - far_f) + np.minimum(a, alpha_ai) * far_f
    return np.clip(a, 0, 1).astype(np.float32)


def adjust_edges(alpha: np.ndarray, shift: float, feather: float) -> np.ndarray:
    H, W = alpha.shape
    out = alpha
    if abs(shift) > 1e-3:
        px = max(1, int(round(abs(shift) * max(H, W) * 0.006)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        out = cv2.dilate(out, ker) if shift > 0 else cv2.erode(out, ker)
    if feather > 1e-3:
        out = gaussian(out, feather * max(H, W) * 0.004)
    return np.clip(out, 0, 1).astype(np.float32)


def apply_strokes(alpha: np.ndarray, strokes: list[Stroke]) -> np.ndarray:
    if not strokes:
        return alpha
    H, W = alpha.shape
    S = max(H, W)
    out = alpha.copy()
    for st in strokes:
        m = np.zeros((H, W), np.float32)
        pts = np.array([[p[0] * W, p[1] * H] for p in st.points], np.float32)
        if len(pts) == 0:
            continue
        r = max(1, int(st.radius * S))
        sh = 8  # précision sous-pixel
        ip = np.round(pts * (1 << sh)).astype(np.int32)
        if len(ip) == 1:
            cv2.circle(m, tuple(int(v) for v in ip[0]), r << sh, 1.0, -1, cv2.LINE_AA, shift=sh)
        else:
            cv2.polylines(m, [ip], False, 1.0, 2 * r, cv2.LINE_AA, shift=sh)
            for p in (ip[0], ip[-1]):
                cv2.circle(m, tuple(int(v) for v in p), r << sh, 1.0, -1, cv2.LINE_AA, shift=sh)
        soft = (1 - float(np.clip(st.hardness, 0, 1))) * r * 0.6
        if soft > 0.5:
            m = gaussian(m, soft)
        if st.mode == "erase":
            out = out * (1 - m)
        else:
            out = np.maximum(out, m)
    return out.astype(np.float32)


def compute_alpha(rgb_lin: np.ndarray, settings: MattingSettings, ai_matte: np.ndarray | None = None,
                  strokes: list[Stroke] | None = None, ai_ok: bool | None = None) -> MattingResult:
    """Alpha à la résolution de ``rgb_lin``.

    ``ai_matte`` : matte IA précalculée (résolution d'inférence) ; si absente
    et nécessaire, elle est calculée ici.
    """
    if ai_ok is None:
        ai_ok = ai.is_available() or ai_matte is not None
    if settings.screen in ("green", "blue"):
        screen = chroma.ScreenInfo(settings.screen, 1.0)
    else:
        screen = chroma.detect_screen(rgb_lin)
    method = resolve_method(settings, screen, ai_ok)
    if method == "none":
        return MattingResult(None, "none", screen.kind, screen.confidence)
    kind = screen.kind or "green"
    alpha = None
    a_ai = None
    if method in ("ai", "hybrid"):
        if ai_matte is None:
            ai_matte = ai.modnet_matte(rgb_lin)
        a_ai = refine_ai(rgb_lin, ai_matte) if method == "ai" else cv2.resize(
            ai_matte, (rgb_lin.shape[1], rgb_lin.shape[0]), interpolation=cv2.INTER_LINEAR)
    if method in ("chroma", "hybrid"):
        alpha = chroma.chroma_alpha(rgb_lin, kind, settings.tolerance, settings.protect_clothes)
        if method == "hybrid":
            alpha = combine_hybrid(alpha, a_ai)
    else:
        alpha = a_ai
    alpha = adjust_edges(alpha, settings.edge_shift, settings.feather)
    alpha = apply_strokes(alpha, strokes or [])
    return MattingResult(alpha, method, kind if method in ("chroma", "hybrid") else None, screen.confidence)


def _propagate(ch: np.ndarray, mask: np.ndarray, sigmas: tuple[float, ...]) -> np.ndarray:
    """Convolution normalisée multi-échelle : étend les valeurs de ``ch`` connues
    sur ``mask`` vers les pixels voisins (les plus proches dominent)."""
    out = np.zeros_like(ch)
    filled = np.zeros_like(ch)
    m = mask.astype(np.float32)
    v = ch * m
    for s in sigmas:
        num = gaussian(v, s)
        den = gaussian(m, s)
        conf = np.clip(den * 6.0, 0, 1)
        est = num / np.maximum(den, 1e-6)
        out += (1 - filled) * conf * est
        filled += (1 - filled) * conf
    rest = 1 - filled
    if (rest > 1e-3).any():
        out += rest * float(ch[mask].mean() if mask.any() else ch.mean())
    return out


def estimate_foreground(rgb_lin: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Couleur du sujet sur les bords semi-transparents, sans contamination de
    l'ancien fond (supprime les liserés sombres ou clairs autour des cheveux et
    des épaules).

    - fond local B : propagé depuis les pixels de fond certains ;
    - démélange I = αF + (1-α)B  ⇒  F = (I - (1-α)B) / α  là où α est assez grand ;
    - pour les α faibles (mèches très fines), couleur propagée depuis le sujet.
    Calcul canal par canal (mémoire bornée).
    """
    H, W = alpha.shape
    S = max(H, W)
    core = alpha > 0.95
    bgm = alpha < 0.05
    edge = (alpha > 0.02) & (alpha < 0.98)
    if not edge.any() or not core.any():
        return rgb_lin
    a_safe = np.maximum(alpha, 0.3)
    w_unmix = np.clip((alpha - 0.3) / 0.4, 0, 1)
    w_replace = np.clip((0.98 - alpha) / 0.3, 0, 1)
    out = np.empty_like(rgb_lin)
    for c in range(3):
        ch = rgb_lin[..., c]
        b_loc = _propagate(ch, bgm, (S * 0.006, S * 0.02, S * 0.06)) if bgm.any() else np.zeros_like(ch)
        f_prop = _propagate(ch, core, (S * 0.003, S * 0.01, S * 0.04))
        f_unmix = np.clip((ch - (1 - alpha) * b_loc) / a_safe, 0, max(1.0, float(ch.max())))
        f = f_prop * (1 - w_unmix) + f_unmix * w_unmix
        out[..., c] = ch * (1 - w_replace) + f * w_replace
    return out
