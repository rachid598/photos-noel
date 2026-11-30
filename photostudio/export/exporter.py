"""Exportation des photographies finales.

- JPEG (qualité réglable, 4:4:4 en haute qualité), PNG, PNG transparent,
  TIFF (LZW), WebP ;
- profil ICC sRGB intégré, résolution d'impression (300 DPI par défaut) ;
- métadonnées conservées ou supprimées ; coordonnées GPS toujours retirées
  par défaut ; orientation EXIF remise à « normale » (déjà appliquée) ;
- renommage par lot, gestion des collisions de noms ;
- les originaux ne sont JAMAIS écrasés (écriture atomique dans un dossier
  d'export distinct, vérification de chemin).
"""
from __future__ import annotations

import io
import os
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..core.color import linear_to_srgb
from ..core.imageio import srgb_icc_bytes

FORMATS = {
    "jpeg": ("JPEG haute qualité", ".jpg"),
    "png": ("PNG", ".png"),
    "png_alpha": ("PNG transparent", ".png"),
    "tiff": ("TIFF", ".tif"),
    "webp": ("WebP", ".webp"),
}

GPS_IFD = 0x8825
ORIENTATION = 0x0112
EXIF_SOFTWARE = 0x0131
MAKERNOTE = 0x927C
PRIVATE_TAGS = (0x013B, 0x8298, 0xA430, 0xA431, 0xA435, 0x9286)  # auteur, copyright, propriétaire, n° série, commentaire


@dataclass
class ExportSettings:
    output_dir: str = ""
    format: str = "jpeg"
    quality: int = 92
    resize_mode: str = "original"  # original | long_edge | print
    long_edge: int = 2400
    dpi: int = 300
    keep_metadata: bool = False
    strip_gps: bool = True
    naming: str = "original"  # original | pattern
    pattern: str = "{nom}"
    prefix: str = ""
    suffix: str = ""
    start_number: int = 1
    overwrite: bool = False  # écraser les fichiers d'export existants (jamais les originaux)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ExportSettings":
        s = cls()
        for k, v in (d or {}).items():
            if k in cls.__dataclass_fields__:
                try:
                    setattr(s, k, type(getattr(s, k))(v))
                except (TypeError, ValueError):
                    pass
        return s


class ExportError(Exception):
    pass


def safe_filename(name: str, max_len: int = 150) -> str:
    """Nom de fichier valide sous Windows/macOS/Linux (accents conservés)."""
    name = unicodedata.normalize("NFC", name)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if name.upper() in {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}:
        name = f"_{name}"
    return (name or "photo")[:max_len]


def build_name(settings: ExportSettings, source: Path, index: int) -> str:
    stem = source.stem
    if settings.naming == "pattern":
        n = settings.start_number + index
        try:
            base = settings.pattern.format(nom=stem, n=n, num=n, numero=n)
        except (KeyError, IndexError, ValueError):
            base = f"{stem}_{n:04d}"
        if "{" not in settings.pattern:  # motif sans variable : on numérote
            base = f"{base}_{n:04d}"
    else:
        base = stem
    return safe_filename(f"{settings.prefix}{base}{settings.suffix}")


def unique_path(directory: Path, base: str, ext: str, reserved: set[str] | None = None,
                overwrite: bool = False) -> Path:
    reserved = reserved if reserved is not None else set()
    cand = directory / f"{base}{ext}"
    i = 2
    while (not overwrite and cand.exists()) or str(cand).lower() in reserved:
        cand = directory / f"{base}_{i}{ext}"
        i += 1
    reserved.add(str(cand).lower())
    return cand


def _clean_exif(exif_bytes: bytes | None, keep: bool, strip_gps: bool) -> bytes | None:
    if not keep or not exif_bytes:
        return None
    try:
        ex = Image.Exif()
        ex.load(exif_bytes)
        ex[ORIENTATION] = 1
        if strip_gps and GPS_IFD in ex:
            del ex[GPS_IFD]
        try:
            sub = ex.get_ifd(0x8769)
            if MAKERNOTE in sub:
                del sub[MAKERNOTE]
        except Exception:
            pass
        ex[EXIF_SOFTWARE] = "PhotoStudio École"
        return ex.tobytes()
    except Exception:
        return None


def to_uint8(rgb_lin: np.ndarray) -> np.ndarray:
    s = linear_to_srgb(np.clip(rgb_lin, 0.0, 1.0))
    # tramage léger : évite les bandes dans les dégradés de fond
    noise = (np.random.default_rng(0).random(s.shape[:2], dtype=np.float32) - 0.5) / 255.0
    return np.clip(s * 255.0 + 0.5 + noise[..., None] * 255.0 * 0.5, 0, 255).astype(np.uint8)


def target_size(w: int, h: int, settings: ExportSettings, print_size: tuple[int, int] | None) -> tuple[int, int]:
    if settings.resize_mode == "print" and print_size:
        pw, ph = print_size
        if (w > h) != (pw > ph):
            pw, ph = ph, pw
        return pw, ph
    if settings.resize_mode == "long_edge" and settings.long_edge > 0:
        s = settings.long_edge / max(w, h)
        if s < 1.0:  # jamais d'agrandissement implicite
            return max(1, round(w * s)), max(1, round(h * s))
    return w, h


def encode_image(rgb_lin: np.ndarray, alpha: np.ndarray | None, settings: ExportSettings,
                 exif: bytes | None = None, print_size: tuple[int, int] | None = None) -> tuple[bytes, str]:
    """Encode l'image ; retourne (octets, extension)."""
    fmt = settings.format if settings.format in FORMATS else "jpeg"
    h, w = rgb_lin.shape[:2]
    tw, th = target_size(w, h, settings, print_size)
    if (tw, th) != (w, h):
        interp = cv2.INTER_AREA if tw < w else cv2.INTER_LANCZOS4
        rgb_lin = cv2.resize(rgb_lin, (tw, th), interpolation=interp)
        if alpha is not None:
            alpha = cv2.resize(alpha, (tw, th), interpolation=interp)
    u8 = to_uint8(rgb_lin)
    if fmt == "png_alpha":
        a = np.ones(u8.shape[:2], np.float32) if alpha is None else np.clip(alpha, 0, 1)
        im = Image.fromarray(np.dstack([u8, (a * 255 + 0.5).astype(np.uint8)]), "RGBA")
    else:
        im = Image.fromarray(u8, "RGB")
    icc = srgb_icc_bytes()
    exif_b = _clean_exif(exif, settings.keep_metadata, settings.strip_gps)
    dpi = (int(settings.dpi), int(settings.dpi))
    buf = io.BytesIO()
    kw: dict = {"icc_profile": icc, "dpi": dpi}
    if exif_b:
        kw["exif"] = exif_b
    ext = FORMATS[fmt][1]
    q = int(np.clip(settings.quality, 1, 100))
    if fmt == "jpeg":
        try:
            im.save(buf, "JPEG", quality=q, subsampling=0 if q >= 90 else 2, optimize=True, **kw)
        except OSError:  # image très peu compressible : Pillow refuse « optimize »
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=q, subsampling=0 if q >= 90 else 2, **kw)
    elif fmt in ("png", "png_alpha"):
        im.save(buf, "PNG", compress_level=6, **kw)
    elif fmt == "tiff":
        im.save(buf, "TIFF", compression="tiff_lzw", **kw)
    elif fmt == "webp":
        kw.pop("dpi", None)
        im.save(buf, "WEBP", quality=q, method=5, **kw)
    return buf.getvalue(), ext


def ensure_not_source(dest: Path, sources: set[str]) -> None:
    d = os.path.normcase(os.path.abspath(dest))
    if d in sources:
        raise ExportError("Refus d'écraser un fichier original.")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-photostudio")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_output_dir(output_dir: str | Path, source_paths: list[str | Path]) -> Path:
    if not output_dir:
        raise ExportError("Choisissez un dossier d'exportation.")
    out = Path(output_dir)
    srcdirs = {os.path.normcase(os.path.abspath(Path(p).parent)) for p in source_paths}
    if os.path.normcase(os.path.abspath(out)) in srcdirs:
        raise ExportError("Le dossier d'export doit être différent du dossier des photos originales.")
    out.mkdir(parents=True, exist_ok=True)
    return out
