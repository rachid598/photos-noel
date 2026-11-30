"""Contrôle qualité automatique : signale les photos « À vérifier ».

Aucune photo n'est jamais supprimée ni écartée automatiquement : les
problèmes sont seulement signalés à l'utilisateur.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from ..core.analysis import Analysis
from ..core.filters import gaussian, resize_max

ISSUE_LABELS = {
    "flou": "Photo floue",
    "exposition": "Exposition incorrecte",
    "cadrage": "Cadrage à vérifier",
    "detourage": "Détourage à vérifier",
    "residus": "Restes de fond vert/bleu sur les contours",
    "resolution": "Résolution insuffisante",
    "visage": "Aucun visage détecté",
}

# Seuils (calibrés sur des images de test synthétiques floutées)
BLUR_FACE_THRESHOLD = 0.06  # P3M (portraits réels) : nets p10 = 0,082 ; flous p90 = 0,047
BLUR_GLOBAL_THRESHOLD = 0.012  # sans visage détecté (P3M : flous p50 = 0,008)


@dataclass
class Issue:
    code: str
    message: str
    severity: str = "warning"  # "warning" ou "info"

    def to_dict(self) -> dict:
        return asdict(self)


def check_prepared(an: Analysis, faces: list, width: int, height: int,
                   min_short_side: int = 1000) -> list[Issue]:
    issues: list[Issue] = []
    if an.face_sharpness is not None:
        if an.face_sharpness < BLUR_FACE_THRESHOLD:
            issues.append(Issue("flou", "Le visage semble flou (mise au point ou bougé)."))
    elif an.sharpness < BLUR_GLOBAL_THRESHOLD:
        issues.append(Issue("flou", "L'image semble floue."))
    if an.p995 < 0.4:  # P3M : normales p10 = 0,70 ; sous-exposées de 1,5 à 1,9 IL p90 = 0,30
        issues.append(Issue("exposition", "Photo très sous-exposée à l'origine : vérifiez le résultat (bruit, couleurs)."))
    elif abs(an.exposure_ev) >= 1.4:
        sens = "sous-exposée" if an.exposure_ev > 0 else "surexposée"
        issues.append(Issue("exposition", f"Photo très {sens} à l'origine : vérifiez le résultat."))
    if an.clip_high > 0.08:  # P3M : surexposées 95 % ; photos normales (fonds blancs) 12 %
        issues.append(Issue("exposition", "Zones brûlées (blanc pur) importantes sur le sujet."))
    if an.face_luma is not None and an.face_luma > 0.75:
        issues.append(Issue("exposition", "Le visage est très clair (risque de peau brûlée)."))
    if min(width, height) < min_short_side:
        issues.append(Issue("resolution", f"Résolution faible ({width} × {height} px)."))
    if not faces:
        issues.append(Issue("visage", "Aucun visage détecté : le cadrage automatique est approximatif.", "info"))
    return issues


def check_crop(flags: list[str]) -> list[Issue]:
    out = []
    if "head_cut" in flags:
        out.append(Issue("cadrage", "La tête est trop près du bord haut de la photo d'origine."))
    if "face_edge" in flags:
        out.append(Issue("cadrage", "Un visage touche le bord du cadre."))
    if "limited" in flags:
        out.append(Issue("cadrage", "Cadrage demandé impossible : la photo d'origine est trop serrée.", "info"))
    if "group" in flags:
        out.append(Issue("cadrage", "Photo de groupe : cadrage élargi pour garder tout le monde.", "info"))
    return out


# Seuils calibrés sur 160 portraits réels P3M-500-NP (docs/rapport-qualite-v1.1.md) :
# rappel 85 % des détourages ratés (IoU < 0,95) pour ≈ 5 % de fausses alertes.
DISAGREEMENT_THRESHOLD = 0.025
MUSH_THRESHOLD = 0.03
CHROMA_AI_THRESHOLD = 0.06


def check_matte_reliability(prep) -> list[Issue]:
    """Contrôle de fiabilité du détourage à partir des indicateurs de préparation."""
    out = []
    if prep is None or prep.method not in ("ai", "hybrid"):
        return out
    if (prep.matte_disagreement or 0) > DISAGREEMENT_THRESHOLD:
        out.append(Issue("detourage", "Détourage incertain : l'IA hésite sur la silhouette (vérifiez le masque)."))
    elif (prep.matte_mush or 0) > MUSH_THRESHOLD:
        out.append(Issue("detourage", "Détourage incertain : zones semi-transparentes inhabituelles."))
    if prep.chroma_ai_disagreement is not None and prep.chroma_ai_disagreement > CHROMA_AI_THRESHOLD:
        out.append(Issue("detourage", "Le fond vert et l'IA ne s'accordent pas (vêtement de la couleur du fond, "
                                      "objet, reflet ?) : vérifiez le masque."))
    return out


def check_matte(alpha: np.ndarray | None, method: str, faces: list | None = None) -> list[Issue]:
    if alpha is None or method in ("none", "source"):
        return []
    a = resize_max(alpha, 512)
    issues = []
    # Portrait : sous le visage, le corps doit descendre jusqu'au bas de l'image
    if faces:
        h, w = a.shape
        fx, fy, fw, fh = faces[0][:4]
        x0, x1 = int(max(0, fx * w)), int(min(w, (fx + fw) * w))
        y0 = int(min(h - 1, (fy + fh * 1.6) * h))
        if x1 > x0 and y0 < h - 2:
            col = a[y0:, x0:x1]
            if float((col > 0.5).mean()) < 0.6:
                issues.append(Issue("detourage", "Une partie du corps ou des vêtements a été retirée avec le fond."))
    fg = float((a > 0.5).mean())
    semi = float(((a > 0.08) & (a < 0.92)).mean())
    if fg < 0.04:
        issues.append(Issue("detourage", "Sujet presque absent après détourage."))
    elif fg > 0.93:
        issues.append(Issue("detourage", "Le fond n'a presque pas été retiré."))
    if semi > 0.07:
        issues.append(Issue("detourage", "Beaucoup de zones semi-transparentes (contours incertains)."))
    m = (a > 0.5).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        areas = sorted(stats[1:, cv2.CC_STAT_AREA], reverse=True)
        if len(areas) > 1 and areas[1] > areas[0] * 0.05 and areas[1] > 200:
            issues.append(Issue("detourage", "Plusieurs zones séparées détectées (objet ou reste de fond ?).", "info"))
    # trous dans le sujet
    inv = (a < 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = a.shape
    for i in range(1, n):
        x, y, cw, ch, ar = stats[i]
        if x > 0 and y > 0 and x + cw < w and y + ch < h and ar > h * w * 0.002:
            issues.append(Issue("detourage", "Trou détecté à l'intérieur du sujet.", "info"))
            break
    return issues


def check_residue(rgb_lin: np.ndarray, alpha: np.ndarray | None, screen: str | None) -> list[Issue]:
    """Recherche des restes de fond vert/bleu dans la bande de contour du résultat."""
    if alpha is None or not screen:
        return []
    rgb = resize_max(rgb_lin, 900)
    a = cv2.resize(alpha, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
    band = (gaussian((a > 0.5).astype(np.float32), 3) - (a > 0.5)) != 0
    band |= (a > 0.05) & (a < 0.95)
    if band.sum() < 50:
        return []
    c = 2 if screen == "blue" else 1
    o = [i for i in (0, 1, 2) if i != c]
    k = rgb[..., c] - np.maximum(rgb[..., o[0]], rgb[..., o[1]])
    rel = k / np.maximum(rgb[..., c], 1e-3)
    bad = float(((rel > 0.35) & (rgb[..., c] > 0.03))[band].mean())
    if bad > 0.04:
        return [Issue("residus", "Des reflets de fond vert/bleu subsistent sur les contours.")]
    return []


def check_output_resolution(crop_w: int, crop_h: int, target: tuple[int, int] | None) -> list[Issue]:
    if not target:
        return []
    tw, th = target
    if crop_w < tw * 0.7 or crop_h < th * 0.7:
        return [Issue("resolution", f"Agrandissement important pour l'impression ({crop_w}×{crop_h} → {tw}×{th}).")]
    return []


def summarize(issues: list[Issue]) -> bool:
    """True si la photo doit être classée « À vérifier »."""
    return any(i.severity == "warning" for i in issues)
