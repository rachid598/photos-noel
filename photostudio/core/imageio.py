"""Lecture des images : JPEG, PNG, TIFF, WebP, HEIC/HEIF.

- Les fichiers originaux sont ouverts en lecture seule et ne sont jamais modifiés.
- L'orientation EXIF est appliquée automatiquement.
- Les profils ICC intégrés (Adobe RGB, Display P3…) sont convertis en sRGB.
- Les chemins contenant des accents fonctionnent sur toutes les plateformes
  (aucun appel à ``cv2.imread`` qui échoue sous Windows avec l'Unicode).
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .color import srgb_to_linear

log = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = 400_000_000  # protège contre les bombes de décompression

try:  # HEIC/HEIF : décodage seul (pi-heif, sans encodeur GPL)
    import pi_heif  # type: ignore

    pi_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except Exception:  # pragma: no cover - dépend de l'installation
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
        HEIF_SUPPORTED = True
    except Exception:
        HEIF_SUPPORTED = False

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".png", ".tif", ".tiff", ".webp", ".bmp"}
if HEIF_SUPPORTED:
    SUPPORTED_EXTENSIONS |= {".heic", ".heif"}

ORIENTATION_TAG = 0x0112


class ImageLoadError(Exception):
    """Fichier illisible, corrompu ou format non pris en charge."""


@dataclass
class LoadedImage:
    rgb: np.ndarray  # float32 linéaire (H, W, 3)
    original_size: tuple[int, int]  # (largeur, hauteur) après orientation
    exif: bytes | None = None
    dpi: tuple[float, float] | None = None
    alpha: np.ndarray | None = None  # transparence d'origine éventuelle
    info: dict = field(default_factory=dict)


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def _read_bytes(path: str | Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


_SRGB_PROFILE = None


def _srgb_profile():
    global _SRGB_PROFILE
    if _SRGB_PROFILE is None:
        _SRGB_PROFILE = ImageCms.createProfile("sRGB")
    return _SRGB_PROFILE


def srgb_icc_bytes() -> bytes:
    return ImageCms.ImageCmsProfile(_srgb_profile()).tobytes()


def _to_srgb(img: Image.Image) -> Image.Image:
    icc = img.info.get("icc_profile")
    if not icc:
        return img
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        desc = (ImageCms.getProfileDescription(src) or "").lower()
        if "srgb" in desc:
            return img
        mode = "RGBA" if img.mode == "RGBA" else "RGB"
        return ImageCms.profileToProfile(img, src, _srgb_profile(), outputMode=mode)
    except Exception as exc:  # profil défectueux : on ignore sans échouer
        log.debug("Profil ICC ignoré : %s", exc)
        return img


def _orientation(img: Image.Image) -> int:
    try:
        return int(img.getexif().get(ORIENTATION_TAG, 1))
    except Exception:
        return 1


def _apply_orientation_array(arr: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return arr[:, ::-1]
    if orientation == 3:
        return arr[::-1, ::-1]
    if orientation == 4:
        return arr[::-1, :]
    if orientation == 5:
        return np.swapaxes(arr, 0, 1)
    if orientation == 6:
        return np.rot90(arr, -1)
    if orientation == 7:
        return np.swapaxes(arr, 0, 1)[::-1, ::-1]
    if orientation == 8:
        return np.rot90(arr, 1)
    return arr


def _decode_high_bit_depth(data: bytes) -> np.ndarray | None:
    """Décode PNG/TIFF 16 bits via OpenCV (Pillow ne gère pas le RGB 16 bits)."""
    import cv2

    buf = np.frombuffer(data, dtype=np.uint8)
    arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
    if arr is None or arr.dtype != np.uint16:
        return None
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    else:
        arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
    return arr.astype(np.float32) / 65535.0


def open_pil(path: str | Path, max_size: int | None = None) -> Image.Image:
    """Ouvre une image (orientée, sRGB, mode RGB/RGBA) avec Pillow."""
    try:
        data = _read_bytes(path)
        img = Image.open(io.BytesIO(data))
        if max_size and img.format == "JPEG":
            img.draft("RGB", (max_size, max_size))
        img.load()
    except FileNotFoundError:
        raise ImageLoadError(f"Fichier introuvable : {Path(path).name}")
    except Exception as exc:
        raise ImageLoadError(f"Image illisible ou corrompue : {Path(path).name} ({exc.__class__.__name__})")
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        img = img.point(lambda v: v / 257).convert("L")
    if img.mode == "CMYK":
        img = _to_srgb(img) if img.info.get("icc_profile") else img
        img = img.convert("RGB")
    elif img.mode == "P":
        img = img.convert("RGBA" if "transparency" in img.info else "RGB")
    elif img.mode in ("LA",):
        img = img.convert("RGBA")
    elif img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    img = _to_srgb(img)
    if max_size and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return img


def load_image(path: str | Path, max_size: int | None = None) -> LoadedImage:
    """Charge une image en RGB linéaire float32.

    ``max_size`` : si fourni, la plus grande dimension est réduite à cette
    valeur (prévisualisations rapides). L'export utilise ``None``.
    """
    path = Path(path)
    try:
        data = _read_bytes(path)
    except FileNotFoundError:
        raise ImageLoadError(f"Fichier introuvable : {path.name}")
    except OSError as exc:
        raise ImageLoadError(f"Lecture impossible : {path.name} ({exc})")
    try:
        head = Image.open(io.BytesIO(data))
        fmt = head.format
        orientation = _orientation(head)
        exif = head.info.get("exif")
        dpi = head.info.get("dpi")
        high_depth = head.mode.startswith("I;16") or (
            fmt in ("PNG", "TIFF") and _bits_per_sample(head) > 8)
    except Exception as exc:
        raise ImageLoadError(f"Image illisible ou corrompue : {path.name} ({exc.__class__.__name__})")

    alpha = None
    rgb = None
    if high_depth and max_size is None:
        arr = _decode_high_bit_depth(data)
        if arr is not None:
            arr = _apply_orientation_array(arr, orientation)
            if arr.shape[2] == 4:
                alpha = np.ascontiguousarray(arr[..., 3])
                arr = arr[..., :3]
            rgb = srgb_to_linear(np.ascontiguousarray(arr))
    if rgb is None:
        img = open_pil(path, max_size=max_size)
        arr8 = np.asarray(img)
        del img
        if arr8.shape[2] == 4:
            alpha = arr8[..., 3].astype(np.float32) / 255.0
            arr8 = arr8[..., :3]
        rgb = srgb_to_linear(np.ascontiguousarray(arr8))  # table de correspondance 8 bits
        del arr8
    if rgb.dtype != np.uint8 and not _finite(rgb):
        raise ImageLoadError(f"Données d'image invalides : {path.name}")
    h, w = rgb.shape[:2]
    if alpha is not None and float(alpha.min()) > 0.999:
        alpha = None
    return LoadedImage(rgb=rgb, original_size=(w, h), exif=exif, dpi=dpi, alpha=alpha,
                       info={"format": fmt, "orientation": orientation})


def _finite(a: np.ndarray) -> bool:
    step = max(1, (1 << 20) // max(1, a.shape[1]))
    return all(np.isfinite(a[r:r + step]).all() for r in range(0, a.shape[0], step))


def _bits_per_sample(img: Image.Image) -> int:
    try:
        bps = img.tag_v2.get(258)  # TIFF BitsPerSample
        if bps:
            return int(bps[0] if isinstance(bps, tuple) else bps)
    except Exception:
        pass
    if img.format == "PNG":
        # Pillow réduit le RGB 16 bits à 8 bits ; on lit l'en-tête IHDR.
        try:
            fp = img.fp
            fp.seek(24)
            return int(fp.read(1)[0])
        except Exception:
            return 8
    return 8


def image_size(path: str | Path) -> tuple[int, int]:
    """Dimensions (après orientation) sans décoder les pixels."""
    with Image.open(path) as img:
        w, h = img.size
        if _orientation(img) in (5, 6, 7, 8):
            w, h = h, w
    return w, h


def make_thumbnail(path: str | Path, size: int = 256) -> Image.Image:
    img = open_pil(path, max_size=size)
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    return img


def read_datetime(path: str | Path) -> str | None:
    """Date de prise de vue EXIF (DateTimeOriginal) si disponible."""
    try:
        with Image.open(path) as img:
            ex = img.getexif()
            sub = ex.get_ifd(0x8769)
            return sub.get(0x9003) or ex.get(0x0132)
    except Exception:
        return None
