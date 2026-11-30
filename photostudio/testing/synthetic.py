"""Générateur de portraits SYNTHÉTIQUES pour les tests et le benchmark.

Aucune photographie réelle n'est utilisée dans le dépôt : ces images
procédurales imitent les difficultés rencontrées (fond vert inégal, ombre
portée, cheveux fins, vêtements verts, lunettes, carnations variées…).
"""
from __future__ import annotations

import cv2
import numpy as np

# Carnations (sRGB 8 bits) de très claire à très foncée
SKIN_TONES = {
    "tres_claire": (241, 214, 196),
    "claire": (224, 182, 152),
    "mate": (198, 146, 110),
    "foncee": (141, 94, 66),
    "tres_foncee": (88, 57, 41),
}


def make_portrait(width: int = 800, height: int = 1000, *, skin: str = "claire",
                  background: str = "green", shirt=(40, 60, 140), hair=(60, 40, 25),
                  curly: bool = False, glasses: bool = False, uneven: float = 0.25,
                  shadow: bool = True, exposure: float = 1.0, cast=(1.0, 1.0, 1.0),
                  noise: float = 0.01, seed: int = 0, two_people: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (image sRGB uint8 H×W×3, alpha vérité terrain float32 H×W)."""
    rng = np.random.default_rng(seed)
    h, w = height, width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if background == "green":
        base = np.array([60, 170, 75], np.float32)
    elif background == "blue":
        base = np.array([40, 90, 190], np.float32)
    elif background == "office":
        base = None
    else:
        base = np.array([200, 200, 200], np.float32)
    if base is not None:
        light = 1.0 - uneven * (((xx / w) - 0.3) ** 2 + ((yy / h) - 0.2) ** 2)
        img = base[None, None, :] * light[..., None]
    else:
        img = np.zeros((h, w, 3), np.float32)
        img[..., 0] = 150 + 60 * np.sin(xx / 37.0)
        img[..., 1] = 140 + 40 * np.cos(yy / 53.0)
        img[..., 2] = 110 + 50 * np.sin((xx + yy) / 71.0)
        for _ in range(12):
            x0, y0 = rng.integers(0, w), rng.integers(0, h)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + rng.integers(40, 200)), int(y0 + rng.integers(40, 200))),
                          tuple(float(v) for v in rng.integers(30, 230, 3)), -1)
    alpha = np.zeros((h, w), np.float32)

    centers = [(w * 0.5, h * 0.38)] if not two_people else [(w * 0.3, h * 0.4), (w * 0.72, h * 0.42)]
    scale = 1.0 if not two_people else 0.75
    for cx, cy in centers:
        hr = int(w * 0.16 * scale)
        # ombre portée sur le fond
        if shadow and base is not None:
            sh = np.zeros((h, w), np.float32)
            cv2.ellipse(sh, (int(cx + hr * 0.5), int(cy + hr * 0.3)), (int(hr * 1.1), int(hr * 1.4)), 0, 0, 360, 1, -1)
            cv2.ellipse(sh, (int(cx + hr * 0.5), int(h)), (int(hr * 3.0), int(h * 0.45)), 0, 0, 360, 1, -1)
            sh = cv2.GaussianBlur(sh, (0, 0), hr * 0.4)
            img *= (1 - 0.35 * sh)[..., None]
        # corps / vêtement
        body = np.zeros((h, w), np.float32)
        cv2.ellipse(body, (int(cx), int(h + hr * 0.6)), (int(hr * 2.8), int(h - cy - hr * 0.4 + hr)), 0, 180, 360, 1, -1)
        img = img * (1 - body[..., None]) + np.array(shirt, np.float32) * body[..., None]
        alpha = np.maximum(alpha, body)
        # cou
        neck = np.zeros((h, w), np.float32)
        cv2.rectangle(neck, (int(cx - hr * 0.38), int(cy + hr * 0.6)), (int(cx + hr * 0.38), int(cy + hr * 1.6)), 1, -1)
        skin_c = np.array(SKIN_TONES.get(skin, SKIN_TONES["claire"]), np.float32)
        img = img * (1 - neck[..., None]) + skin_c * 0.85 * neck[..., None]
        alpha = np.maximum(alpha, neck)
        # cheveux (masse)
        hair_m = np.zeros((h, w), np.float32)
        cv2.ellipse(hair_m, (int(cx), int(cy - hr * 0.15)), (int(hr * 1.12), int(hr * 1.22)), 0, 180, 360, 1, -1)
        cv2.ellipse(hair_m, (int(cx), int(cy - hr * 0.15)), (int(hr * 1.12), int(hr * 0.6)), 0, 0, 180, 1, -1)
        img = img * (1 - hair_m[..., None]) + np.array(hair, np.float32) * hair_m[..., None]
        alpha = np.maximum(alpha, hair_m)
        # mèches fines (cheveux fins / bouclés)
        strands = np.zeros((h, w), np.float32)
        for i in range(140 if curly else 90):
            ang = rng.uniform(np.pi * 1.05, np.pi * 1.95)
            r0 = hr * 1.05
            x0, y0 = cx + r0 * np.cos(ang), cy - hr * 0.15 + r0 * 1.1 * np.sin(ang)
            pts = [(x0, y0)]
            L = rng.uniform(hr * 0.15, hr * 0.45)
            for t in range(8):
                a2 = ang + (np.sin(t * 1.7 + i) * 0.9 if curly else rng.normal(0, 0.08))
                x0 += np.cos(a2) * L / 8
                y0 += np.sin(a2) * L / 8
                pts.append((x0, y0))
            cv2.polylines(strands, [np.array(pts, np.int32)], False, 1.0, 1, cv2.LINE_AA)
        strands *= 0.7
        img = img * (1 - strands[..., None]) + np.array(hair, np.float32) * strands[..., None]
        alpha = np.maximum(alpha, strands)
        # visage
        face = np.zeros((h, w), np.float32)
        cv2.ellipse(face, (int(cx), int(cy + hr * 0.1)), (int(hr * 0.78), int(hr)), 0, 0, 360, 1, -1)
        face = cv2.GaussianBlur(face, (0, 0), 1.2)
        shade = 1.0 - 0.18 * np.clip((xx - cx) / hr, 0, 1)
        img = img * (1 - face[..., None]) + (skin_c * shade[..., None]) * face[..., None]
        alpha = np.maximum(alpha, face)
        # yeux, bouche, sourcils (détails pour la détection de visage)
        for dx in (-0.32, 0.32):
            cv2.ellipse(img, (int(cx + dx * hr), int(cy)), (int(hr * 0.14), int(hr * 0.07)), 0, 0, 360, (245, 245, 245), -1)
            cv2.circle(img, (int(cx + dx * hr), int(cy)), int(hr * 0.06), (50, 35, 25), -1)
            cv2.line(img, (int(cx + (dx - 0.15) * hr), int(cy - hr * 0.2)), (int(cx + (dx + 0.15) * hr), int(cy - hr * 0.22)),
                     tuple(float(v) for v in hair), max(2, hr // 18))
        cv2.ellipse(img, (int(cx), int(cy + hr * 0.55)), (int(hr * 0.25), int(hr * 0.08)), 0, 0, 180, (150, 60, 60), max(2, hr // 20))
        cv2.line(img, (int(cx), int(cy + hr * 0.05)), (int(cx - hr * 0.06), int(cy + hr * 0.3)), tuple(float(v) for v in skin_c * 0.75), 2)
        if glasses:
            for dx in (-0.32, 0.32):
                cv2.circle(img, (int(cx + dx * hr), int(cy)), int(hr * 0.22), (20, 20, 20), max(2, hr // 25))
            cv2.line(img, (int(cx - hr * 0.1), int(cy)), (int(cx + hr * 0.1), int(cy)), (20, 20, 20), max(2, hr // 25))
    # dominante, exposition, bruit
    img = img / 255.0
    lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    lin = lin * np.array(cast, np.float32) * exposure
    lin = lin + rng.normal(0, noise, lin.shape) * np.sqrt(np.clip(lin, 0.001, 1))
    lin = np.clip(lin, 0, 1)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8), np.clip(alpha, 0, 1)


def save_jpeg(path, rgb_u8: np.ndarray, quality: int = 92, exif: bytes | None = None) -> None:
    from PIL import Image

    im = Image.fromarray(rgb_u8)
    kw = {"quality": quality}
    if exif:
        kw["exif"] = exif
    with open(path, "wb") as f:
        im.save(f, "JPEG", **kw)
